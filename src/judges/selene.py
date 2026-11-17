"""Atla Selene (or any chat LLM) as a 1-5 rubric judge over whole solutions."""

import re

from src.data import load_solutions, remove_boxed_answer, strip_final_answer
from src.prompts import SELENE_FINAL_ANSWER_SECTION, SELENE_NO_FINAL_ANSWER_SECTION, SELENE_PROMPT, SELENE_RUBRIC
from src.utils import ensure_parent, fix_byte_level

ANSWER_REMOVAL = {"boxed": remove_boxed_answer, "full": strip_final_answer, "none": lambda text: text}


def make_prompt(question, solution_text, final_answer=None, include_final_answer=True, answer_removal="boxed"):
    """answer_removal (only when include_final_answer is false):
    boxed = drop first and last \\boxed{} (original behaviour), full = also drop the leading
    `**Final Answer** ... </think>` header (src.data.strip_final_answer), none = text already stripped."""
    if include_final_answer:
        final_answer_section = SELENE_FINAL_ANSWER_SECTION.format(final_answer=final_answer)
    else:
        final_answer_section = SELENE_NO_FINAL_ANSWER_SECTION
        solution_text = ANSWER_REMOVAL[answer_removal](solution_text)
    return SELENE_PROMPT.format(user_input=question, assistant_response=solution_text,
                                final_answer_section=final_answer_section, rubric=SELENE_RUBRIC)


def generate(prompt, model, tokenizer, temperature=0.01, max_new_tokens=512, device="cuda", double_bos=True):
    """Generate one response from a chat-style transformers model.

    double_bos=True reproduces the original behaviour: the chat template already starts with
    <|begin_of_text|> and tokenizer() adds a second one. False tokenizes like vLLM (single BOS).
    """
    try:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text], return_tensors="pt", add_special_tokens=double_bos).to(device)
        generated_ids = model.generate(model_inputs.input_ids, attention_mask=model_inputs.attention_mask, temperature=temperature, max_new_tokens=max_new_tokens, do_sample=True, pad_token_id=tokenizer.eos_token_id)
        generated_ids = [output_ids[len(input_ids) :] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
        return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    except Exception as error:
        print(f"Error in generate: {error}")
        return None


_RESULT = re.compile(r"\*\*Result:?\*\*:?\s*\[?\s*([1-5])\b")                 # "**Result:** 4", "**Result:**\n4", "[4]", "4/5"
_SCORE_FALLBACK = re.compile(r"\b(?:Score|Result)\s*:\s*\**\s*\[?\s*([1-5])\b")  # "Score: 5" (not rubric lines "Score 1: ...")
_REASONING = re.compile(r"\*\*Reasoning:\*\*(.*?)(?=\*\*Result|\Z)", re.DOTALL)


def parse_response(response):
    """(critique, score) from a "**Reasoning:** ... **Result:** N" answer. The score is the last "**Result:** N"
    anywhere in the text (also on the next line), else the last "Score: N"; the critique is the text between
    "**Reasoning:**" and "**Result:**". (Until 2026-11-17 both were read line by line: the score only when it was on
    the same line as "**Result:**", the critique only from the first line.)"""
    if not response:
        return None, None
    results = _RESULT.findall(response) or _SCORE_FALLBACK.findall(response)
    score = int(results[-1]) if results else None
    found = _REASONING.search(response)
    critique = found.group(1).strip() if found else None
    if critique and "<userStyle>" in critique:
        critique = critique.split("<userStyle>", 1)[0].strip()
    return critique, score


def reparse_results(path):
    """Re-score a vLLM judge result CSV from its saved `responses` column with the current parse_response
    (score / critique columns are overwritten; nothing is re-generated). generation.prefill / answer_marker are
    taken from the run's `<name>.config.yaml` next to the CSV."""
    import ast
    from pathlib import Path

    import pandas as pd
    import yaml

    path = Path(path)
    gen = (yaml.safe_load(path.with_suffix(".config.yaml").read_text(encoding="utf-8")) or {}).get("generation", {})
    df = pd.read_csv(path)
    df["critique"] = df["critique"].astype(object)  # lists go in; pandas 3 reads these columns as strict strings
    df["score"] = df["score"].astype(object)
    for index, raw in df["responses"].items():
        if not isinstance(raw, str):
            continue
        texts = [answer_text(r, gen.get("prefill"), gen.get("answer_marker")) for r in ast.literal_eval(raw)]
        parsed = [parse_response(text) for text in texts]
        df.at[index, "critique"] = [c for c, _ in parsed if c is not None]
        df.at[index, "score"] = [s for _, s in parsed if s is not None]
    df.to_csv(path, index=False)
    return df


def _init_output(solutions_df):
    output_df = solutions_df.copy()
    for column in ("critique", "score", "prompt"):
        if column not in output_df.columns:
            output_df[column] = None
    return output_df


def answer_text(text, prefill=None, answer_marker=None):
    """The part of a completion to parse: `prefill` + completion, cut after the last `answer_marker` (e.g. "</think>"
    for reasoning models; None if the marker never appears = reasoning did not finish)."""
    text = (prefill or "") + fix_byte_level(text)
    if answer_marker:
        if answer_marker not in text:
            return None
        text = text.rsplit(answer_marker, 1)[1]
    return text


def _store(output_df, index, prompt, responses):
    scores, critiques = [], []
    for response in responses:
        critique, score = parse_response(response) if response else (None, None)
        if critique is not None:
            critiques.append(critique)
        if score is not None:
            scores.append(score)
    output_df.at[index, "critique"] = critiques
    output_df.at[index, "score"] = scores
    output_df.at[index, "prompt"] = prompt
    return scores


def judge_df(solutions_df, model, tokenizer, save_path, judge_runs=1, temperature=0.01, max_new_tokens=512, device="cuda", include_final_answer=True, answer_removal="boxed", double_bos=True, log_every=10):
    """transformers backend: one solution at a time, saved after every solution."""
    output_df = _init_output(solutions_df)
    for index, row in output_df.iterrows():
        final_answer = row.get("final_answer") if include_final_answer else None
        prompt = make_prompt(row["question"], row["solution_text"], final_answer, include_final_answer, answer_removal)
        responses = [generate(prompt, model, tokenizer, temperature, max_new_tokens, device, double_bos) for _ in range(int(judge_runs))]
        scores = _store(output_df, index, prompt, responses)
        if index % log_every == 0:
            print(f"[{index}/{len(output_df)}] scores={scores}")
        output_df.to_csv(save_path, index=False)
    return output_df


VLLM_QUANTIZATION = {None: None, "none": None}  # anything else (fp8, awq, ...) is passed through to vLLM


def load_vllm(model_cfg, vllm_cfg):
    import os

    # FlashInfer's top-k/top-p sampler JIT-compiles CUDA code and needs nvcc (no system CUDA toolkit here);
    # vLLM's PyTorch sampler needs no compilation. Must be set before vllm is imported.
    if not vllm_cfg.get("flashinfer_sampler", False):
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM

    quantization = model_cfg.get("quantization")
    if quantization in ("4bit", "8bit"):
        raise ValueError(f"quantization={quantization!r} is bitsandbytes, which vLLM >= 0.33 no longer supports. Use fp8 (or an AWQ/GPTQ checkpoint).")
    tokenizer = None
    if model_cfg.get("tokenizer_class"):
        from src.models import patched_tokenizer_dir
        tokenizer = patched_tokenizer_dir(model_cfg["id"], model_cfg["tokenizer_class"])
    return LLM(
        model=model_cfg["id"],
        tokenizer=tokenizer,
        quantization=VLLM_QUANTIZATION.get(quantization, quantization),
        dtype=model_cfg.get("dtype", "auto"),
        max_model_len=int(vllm_cfg.get("max_model_len", 4096)),
        gpu_memory_utilization=float(vllm_cfg.get("gpu_memory_utilization", 0.85)),
        kv_cache_dtype=vllm_cfg.get("kv_cache_dtype", "auto"),
        enforce_eager=bool(vllm_cfg.get("enforce_eager", False)),
        seed=int(vllm_cfg.get("seed", 0)),
    )


def judge_df_vllm(solutions_df, llm, save_path, judge_runs=1, temperature=0.01, max_new_tokens=512, include_final_answer=True, answer_removal="boxed", batch_size=256, seed=0, max_model_len=4096, top_p=1.0, prefill=None, answer_marker=None):
    """vLLM backend: prompts are sent in batches of `batch_size` (vLLM batches them on the GPU),
    saved after every batch. Prompts that don't fit into max_model_len are skipped (empty score list).

    prefill: text the assistant answer starts with (e.g. a short closed think block, so a reasoning model skips its
    reasoning); the prompt is then passed as token ids. answer_marker: only the text after its last occurrence is
    parsed (e.g. "</think>"). Per solution, `output_tokens` and `finish_reasons` ("length" = cut off) are stored."""
    from vllm import SamplingParams

    output_df = _init_output(solutions_df)
    output_df["prompt_tokens"] = None
    output_df["output_tokens"] = None
    output_df["finish_reasons"] = None
    output_df["responses"] = None   # full completions (incl. reasoning), for inspecting parse failures
    tokenizer = llm.get_tokenizer()
    max_prompt_tokens = max_model_len - max_new_tokens
    params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_new_tokens, n=int(judge_runs), seed=seed)

    jobs = []
    for index, row in output_df.iterrows():
        final_answer = row.get("final_answer") if include_final_answer else None
        prompt = make_prompt(row["question"], row["solution_text"], final_answer, include_final_answer, answer_removal)
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text + (prefill or ""), add_special_tokens=False).input_ids
        n_tokens = len(ids)
        output_df.at[index, "prompt_tokens"] = n_tokens
        if n_tokens > max_prompt_tokens:
            print(f"Skipping row {index}: prompt has {n_tokens} tokens > {max_prompt_tokens} (raise vllm.max_model_len)")
            _store(output_df, index, prompt, [])
            continue
        jobs.append((index, prompt, messages, ids))

    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        if prefill:  # chat templates drop/alter a prefilled assistant turn, so the prompt goes in as token ids
            outputs = llm.generate([{"prompt_token_ids": ids} for *_, ids in batch], params, use_tqdm=True)
        else:
            outputs = llm.chat([messages for _, _, messages, _ in batch], params, use_tqdm=True)
        for (index, prompt, _, _), output in zip(batch, outputs):
            _store(output_df, index, prompt, [answer_text(c.text, prefill, answer_marker) for c in output.outputs])
            output_df.at[index, "output_tokens"] = [len(c.token_ids) for c in output.outputs]
            output_df.at[index, "finish_reasons"] = [c.finish_reason for c in output.outputs]
            output_df.at[index, "responses"] = [fix_byte_level(c.text) for c in output.outputs]
        output_df.to_csv(save_path, index=False)
        print(f"Saved {min(start + batch_size, len(jobs))}/{len(jobs)}", flush=True)
    output_df.to_csv(save_path, index=False)
    return output_df


def run(cfg):
    import json
    from time import perf_counter

    backend = cfg.get("backend", "hf")
    include_final = cfg["include_final_answer"]
    solutions_df = load_solutions(cfg["data"], include_final)
    save_path = ensure_parent(cfg["output"]["solutions"])
    gen = cfg.get("generation", {})
    common = dict(
        save_path=save_path,
        judge_runs=cfg.get("judge_runs", 1),
        temperature=gen.get("temperature", 0.01),
        max_new_tokens=gen.get("max_new_tokens", 512),
        include_final_answer=include_final,
        answer_removal=cfg.get("answer_removal", "boxed"),
    )
    print(f"Judging {len(solutions_df)} solutions with backend={backend}")

    t0 = perf_counter()
    stats = {"backend": backend, "model": cfg["model"]["id"], "quantization": cfg["model"].get("quantization")}
    if backend == "hf":
        import torch

        from src.models import get_device, load_hf_model

        device = get_device(cfg.get("device", "auto"))
        model, tokenizer = load_hf_model(cfg["model"])
        t1 = perf_counter()
        output_df = judge_df(solutions_df, model, tokenizer, device=device, double_bos=cfg.get("hf", {}).get("double_bos", True), **common)
        if torch.cuda.is_available():
            stats["peak_gpu_memory_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    elif backend == "vllm":
        vllm_cfg = cfg.get("vllm", {})
        llm = load_vllm(cfg["model"], vllm_cfg)
        t1 = perf_counter()
        output_df = judge_df_vllm(solutions_df, llm, batch_size=int(vllm_cfg.get("batch_size", 256)), seed=int(vllm_cfg.get("seed", 0)), max_model_len=int(vllm_cfg.get("max_model_len", 4096)),
                                  top_p=float(gen.get("top_p", 1.0)), prefill=gen.get("prefill"), answer_marker=gen.get("answer_marker"), **common)
        stats["vllm"] = vllm_cfg
        tokens = [t for ts in output_df["output_tokens"].dropna() for t in ts]
        reasons = [r for rs in output_df["finish_reasons"].dropna() for r in rs]
        stats["mean_output_tokens"] = round(sum(tokens) / max(len(tokens), 1), 1)
        stats["max_output_tokens"] = max(tokens, default=0)
        stats["cut_off_at_max_new_tokens"] = reasons.count("length")
    else:
        raise ValueError(f"Unknown backend {backend!r} (use hf or vllm)")
    t2 = perf_counter()

    n = len(output_df)
    stats.update({
        "n_solutions": n,
        "judge_runs": common["judge_runs"],
        "load_seconds": round(t1 - t0, 1),
        "judge_seconds": round(t2 - t1, 1),
        "seconds_per_solution": round((t2 - t1) / max(n, 1), 3),
        "parse_failures": int(output_df["score"].map(lambda scores: len(scores) == 0).sum()),
    })
    with open(save_path.with_suffix(".stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
