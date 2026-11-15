"""LLM classification of solution steps into reasoning categories, aggregated per solution.

Backends: `ollama` (one request per step, as in exp_002) and `vllm` (batched on the GPU; needs the `vllm` conda env).
Resumable: steps already classified in the output CSV (non-empty `status`, or `prediction` for old files) are skipped.

Step table columns written: solution_id, step_index, step_text, prediction (comma-separated labels), response (the
model's answer text, reasoning removed), status (ok | no_label | no_answer | too_long), output_tokens, one 0/1 column
per category.
"""

import json
import os
import re
import time

import pandas as pd

from src.data import load_question_ids, read_csv
from src.utils import ensure_parent


def make_single_prompt(step_text, categories):
    cat_list = ", ".join(categories)
    return f"""Classify this math step into exactly one of these categories
    ({cat_list}).
    Return only the category name.\n\nStep: {step_text}\nCategory:"""


def make_multi_prompt(step_text, categories):
    cat_list = ", ".join(categories)
    return f"""Classify this math step into one or more of these categories:
{cat_list}

Select all categories that apply. Return only the category names,
separated by commas. Do not include explanations.

Step: {step_text}
Categories:"""


def parse_labels(text, categories, multi=True):
    """Category names found in `text` ("bounding inequality" counts as "bounding_inequality"): all distinct ones
    (multi) or the first one; [] / None if there are none."""
    text = (text or "").strip().lower()
    alternatives = (re.escape(c).replace("_", "[ _]") for c in sorted(categories, key=len, reverse=True))
    pattern = r"\b(" + "|".join(alternatives) + r")\b"
    found = (m.lower().replace(" ", "_") for m in re.findall(pattern, text, flags=re.IGNORECASE))
    matches = list(dict.fromkeys(found))
    if multi:
        return matches
    return matches[0] if matches else None


def extract_answer(text, answer_marker=None):
    """The final answer part of a completion: the text after the last `answer_marker` (None if a marker is set but
    missing, i.e. the model never finished reasoning), without <think> blocks and special tokens like <|end|>."""
    if answer_marker:
        if answer_marker not in text:
            return None
        text = text.rsplit(answer_marker, 1)[1]
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL)
    text = re.sub(r"<\|[^|>]*\|>", " ", text)
    return text.strip()


def _byte_level_table():
    """Inverse of GPT-2's bytes_to_unicode: the printable character used for each byte in byte-level BPE vocabularies."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTE_DECODER = _byte_level_table()


def fix_byte_level(text):
    """Undo raw byte-level BPE symbols ("Ġword", "Ċ") that some tokenizer/transformers combinations return from
    decode (seen with DeepSeek-R1-0528-Qwen3-8B under transformers 5). Text without such symbols is unchanged."""
    if "Ġ" not in text and "Ċ" not in text:
        return text
    out = bytearray()
    for ch in text:
        if ch in _BYTE_DECODER:
            out.append(_BYTE_DECODER[ch])
        else:
            out.extend(ch.encode("utf-8"))
    return out.decode("utf-8", errors="replace")


def _result(answer, categories, multi, output_tokens=None):
    if answer is None:
        return {"prediction": None, "response": None, "status": "no_answer", "output_tokens": output_tokens}
    labels = parse_labels(answer, categories, multi)
    prediction = ",".join(labels) if multi else labels
    return {"prediction": prediction or None, "response": answer, "status": "ok" if labels else "no_label",
            "output_tokens": output_tokens}


# --- backends: predict(list of step texts) -> list of result dicts ---------------------------------------------


class OllamaClassifier:
    """One request per step; `ollama.parallel` requests in flight at once (the server must allow as many:
    OLLAMA_NUM_PARALLEL). Reasoning (think=true / low / medium / high) comes back separately and is ignored."""

    def __init__(self, cfg, categories):
        self.model_name = cfg["model"]["name"]
        self.clf = cfg.get("classifier", {})
        self.categories = categories
        self.multi = self.clf.get("multi_label", True)
        ocfg = cfg.get("ollama", {})
        self.parallel = int(ocfg.get("parallel", 1))
        self.options = {"num_predict": self.clf.get("num_predict", 50), "temperature": self.clf.get("temperature", 0.0)}
        if ocfg.get("num_ctx"):
            self.options["num_ctx"] = int(ocfg["num_ctx"])
        if ocfg.get("seed") is not None:
            self.options["seed"] = int(ocfg["seed"])

    def _one(self, step_text):
        import ollama

        prompt = (make_multi_prompt if self.multi else make_single_prompt)(step_text, self.categories)
        raw_prompt = self.clf.get("raw_prompt")
        if raw_prompt:
            # Hand-written chat format with a prefilled answer start (e.g. gpt-oss: open the `final` channel directly,
            # so the model skips its reasoning, which Ollama's think option cannot switch off). {prompt} = the user turn.
            response = ollama.generate(model=self.model_name, prompt=raw_prompt.replace("{prompt}", prompt), raw=True,
                                       options=self.options)
            # if Ollama's output parser still runs, the text may come back as "thinking" instead of "response"
            text = response.get("response") or response.get("thinking") or ""
            text = re.split(r"<\|(?:end|return|call|start|channel)\|>", text)[0]
        else:
            response = ollama.chat(model=self.model_name, think=self.clf.get("think", False),
                                   messages=[{"role": "user", "content": prompt}], options=self.options)
            text = response["message"]["content"] or ""
        answer = extract_answer(text)
        if not answer and response.get("done_reason") == "length":
            answer = None  # ran out of tokens while reasoning
        return _result(answer, self.categories, self.multi, response.get("eval_count"))

    def predict(self, step_texts):
        if self.parallel <= 1:
            return [self._one(t) for t in step_texts]
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(self.parallel) as pool:
            return list(pool.map(self._one, step_texts))


class VllmClassifier:
    def __init__(self, cfg, categories):
        # FlashInfer's sampler JIT-compiles CUDA code and needs nvcc; must be set before vllm is imported.
        vcfg = cfg.get("vllm", {})
        if not vcfg.get("flashinfer_sampler", False):
            os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams

        model_cfg = cfg["model"]
        model = model_cfg["id"]
        if model_cfg.get("download_ignore"):  # e.g. gpt-oss ships extra copies of the weights (original/, metal/)
            from huggingface_hub import snapshot_download
            model = snapshot_download(model_cfg["id"], ignore_patterns=list(model_cfg["download_ignore"]))

        kwargs = dict(
            model=model,
            quantization=model_cfg.get("quantization"),
            dtype=model_cfg.get("dtype", "auto"),
            max_model_len=int(vcfg.get("max_model_len", 4096)),
            gpu_memory_utilization=float(vcfg.get("gpu_memory_utilization", 0.9)),
            cpu_offload_gb=float(vcfg.get("cpu_offload_gb", 0)),
            kv_cache_dtype=vcfg.get("kv_cache_dtype", "auto"),
            enforce_eager=bool(vcfg.get("enforce_eager", False)),
            seed=int(vcfg.get("seed", 0)),
        )
        for key in ("max_num_seqs", "limit_mm_per_prompt", "max_num_batched_tokens", "attention_backend", "tokenizer_mode",
                    "trust_remote_code"):
            if vcfg.get(key) is not None:
                kwargs[key] = vcfg[key]
        self.llm = LLM(**kwargs)

        clf = cfg.get("classifier", {})
        self.categories = categories
        self.multi = clf.get("multi_label", True)
        self.max_new_tokens = int(clf.get("num_predict", 50))
        self.max_prompt_tokens = kwargs["max_model_len"] - self.max_new_tokens
        self.answer_marker = clf.get("answer_marker")
        self.chat_template_kwargs = clf.get("chat_template_kwargs") or {}
        self.system_prompt = clf.get("system_prompt")
        self.prefill = clf.get("prefill")  # start of the assistant answer, e.g. "<think>\n\n</think>\n\n" (skip reasoning)
        self.skip_special_tokens = bool(clf.get("skip_special_tokens", True))
        self.params = SamplingParams(
            temperature=float(clf.get("temperature", 0.0)),
            top_p=float(clf.get("top_p", 1.0)),
            max_tokens=self.max_new_tokens,
            seed=int(vcfg.get("seed", 0)),
            skip_special_tokens=bool(clf.get("skip_special_tokens", True)),
            stop=list(clf.get("stop") or []) or None,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def _messages(self, step_text):
        prompt = (make_multi_prompt if self.multi else make_single_prompt)(step_text, self.categories)
        messages = [{"role": "system", "content": self.system_prompt}] if self.system_prompt else []
        return messages + [{"role": "user", "content": prompt}]

    def predict(self, step_texts):
        results = [None] * len(step_texts)
        jobs = []
        for i, step_text in enumerate(step_texts):
            # the prompt is built here (chat template + optional prefill) and passed as token ids, because chat
            # templates handle a prefilled assistant turn differently (R1's drops everything before </think>)
            text = self.tokenizer.apply_chat_template(self._messages(step_text), tokenize=False,
                                                      add_generation_prompt=True, **self.chat_template_kwargs)
            ids = self.tokenizer(text + (self.prefill or ""), add_special_tokens=False).input_ids
            if len(ids) > self.max_prompt_tokens:
                results[i] = {"prediction": None, "response": None, "status": "too_long", "output_tokens": 0}
            else:
                jobs.append((i, {"prompt_token_ids": ids}))
        if jobs:
            outputs = self.llm.generate([p for _, p in jobs], self.params, use_tqdm=True)
            for (i, _), output in zip(jobs, outputs):
                completion = output.outputs[0]
                text = fix_byte_level(completion.text)
                for stop in self.params.stop or []:  # vLLM misses stops hidden behind byte-level symbols
                    text = text.split(stop, 1)[0]
                answer = extract_answer(text, self.answer_marker)
                results[i] = _result(answer, self.categories, self.multi, len(completion.token_ids))
        return results


BACKENDS = {"ollama": OllamaClassifier, "vllm": VllmClassifier}


# --- task ----------------------------------------------------------------------------------------------------------


def _hms(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def classify_steps(solutions_df, steps_df, question_ids, categories, classifier, step_output_path,
                   solution_output_path, batch_size=50, skip_header=True):
    target_solutions = solutions_df[solutions_df["question_id"].isin(question_ids)].copy()
    target_steps = steps_df[steps_df["solution_id"].isin(target_solutions["solution_id"])].copy()
    if skip_header and "is_header" in target_steps:
        target_steps = target_steps[~target_steps["is_header"].astype(bool)]
    target_steps = target_steps.reset_index(drop=True)
    result_cols = ["prediction", "response", "status", "output_tokens"]
    for col in result_cols:
        target_steps[col] = None

    if os.path.exists(step_output_path):
        saved = pd.read_csv(step_output_path)
        done_col = "status" if "status" in saved else "prediction"
        saved = saved.dropna(subset=[done_col]).set_index(["solution_id", "step_index"])
        saved = saved[[c for c in result_cols if c in saved]]
        target_steps = target_steps.set_index(["solution_id", "step_index"])
        for col in saved:
            target_steps.loc[saved.index.intersection(target_steps.index), col] = saved[col]
        if done_col == "prediction":
            target_steps.loc[target_steps["prediction"].notna(), "status"] = "ok"
        target_steps = target_steps.reset_index()

    pending = target_steps.index[target_steps["status"].isna()].tolist()
    print(f"Total steps: {len(target_steps)} | already classified: {len(target_steps) - len(pending)} | remaining: {len(pending)}")

    started = time.perf_counter()
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        results = classifier.predict([str(t).strip() for t in target_steps.loc[batch, "step_text"]])
        for idx, result in zip(batch, results):
            for col, value in result.items():
                target_steps.at[idx, col] = value
        target_steps.to_csv(step_output_path, index=False)
        done = min(start + batch_size, len(pending))
        spent = time.perf_counter() - started
        left = spent / done * (len(pending) - done)
        print(f"Saved {done}/{len(pending)} newly classified steps | {done / spent:.1f} steps/s | "
              f"elapsed {_hms(spent)} | ~{_hms(left)} left", flush=True)
    elapsed = time.perf_counter() - started

    for cat in categories:
        target_steps[cat] = target_steps["prediction"].apply(
            lambda pred: int(cat in [label.strip() for label in str(pred).split(",")]) if pd.notna(pred) else 0)
    category_counts = target_steps.groupby("solution_id")[categories].sum().reset_index()
    solution_features = target_solutions.merge(category_counts, on="solution_id", how="left")
    solution_features[categories] = solution_features[categories].fillna(0).astype(int)

    target_steps.to_csv(step_output_path, index=False)
    solution_features.to_csv(solution_output_path, index=False)

    status_counts = target_steps["status"].value_counts().to_dict()
    stats = {"steps": len(target_steps), "classified_this_run": len(pending), "seconds_this_run": round(elapsed, 1),
             "steps_per_second": round(len(pending) / elapsed, 2) if pending and elapsed else None,
             "status_counts": status_counts,
             "mean_output_tokens": float(pd.to_numeric(target_steps["output_tokens"], errors="coerce").mean())}
    with open(str(step_output_path).rsplit(".", 1)[0] + ".stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    return target_steps, solution_features


def run(cfg):
    data = cfg["data"]
    solutions_df = read_csv(data["solutions"])
    steps_df = read_csv(data["steps"])
    if data.get("question_ids"):
        question_ids = load_question_ids(data["question_ids"])
    else:
        question_ids = read_csv(data["questions"])["question_id"].tolist()
    if data.get("limit"):
        question_ids = question_ids[: int(data["limit"])]
    if data.get("solution_limit"):
        solutions_df = solutions_df[solutions_df["question_id"].isin(question_ids)].head(int(data["solution_limit"]))

    backend = cfg.get("backend", "ollama")
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; choose one of {list(BACKENDS)}")
    classifier = BACKENDS[backend](cfg, cfg["categories"])
    classify_steps(
        solutions_df, steps_df, question_ids,
        categories=cfg["categories"],
        classifier=classifier,
        step_output_path=ensure_parent(cfg["output"]["steps"]),
        solution_output_path=ensure_parent(cfg["output"]["solutions"]),
        batch_size=cfg.get("batch_size", 50),
        skip_header=cfg.get("skip_header", True),
    )
