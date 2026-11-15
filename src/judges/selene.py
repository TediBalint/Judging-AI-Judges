"""Atla Selene (or any chat LLM) as a 1-5 rubric judge over whole solutions."""

from src.data import load_solutions, remove_boxed_answer, strip_final_answer
from src.prompts import SELENE_FINAL_ANSWER_SECTION, SELENE_NO_FINAL_ANSWER_SECTION, SELENE_PROMPT, SELENE_RUBRIC
from src.utils import ensure_parent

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


def parse_response(response):
    try:
        lines = [line.strip() for line in response.splitlines() if line.strip()]
        critique = None
        score = None
        for line in lines:
            if line.startswith("**Reasoning:**"):
                critique = line.replace("**Reasoning:**", "").strip()
            elif line.startswith("**Result:**"):
                score = int(line.replace("**Result:**", "").strip())
        if critique and "<userStyle>" in critique:
            critique = critique.split("<userStyle>", 1)[0].strip()
        return critique, score
    except (TypeError, ValueError) as error:
        print(f"Error parsing Selene response: {error}")
        return None, None


def _init_output(solutions_df):
    output_df = solutions_df.copy()
    for column in ("critique", "score", "prompt"):
        if column not in output_df.columns:
            output_df[column] = None
    return output_df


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
    return LLM(
        model=model_cfg["id"],
        quantization=VLLM_QUANTIZATION.get(quantization, quantization),
        dtype=model_cfg.get("dtype", "auto"),
        max_model_len=int(vllm_cfg.get("max_model_len", 4096)),
        gpu_memory_utilization=float(vllm_cfg.get("gpu_memory_utilization", 0.85)),
        kv_cache_dtype=vllm_cfg.get("kv_cache_dtype", "auto"),
        enforce_eager=bool(vllm_cfg.get("enforce_eager", False)),
        seed=int(vllm_cfg.get("seed", 0)),
    )


def judge_df_vllm(solutions_df, llm, save_path, judge_runs=1, temperature=0.01, max_new_tokens=512, include_final_answer=True, answer_removal="boxed", batch_size=256, seed=0, max_model_len=4096):
    """vLLM backend: prompts are sent in batches of `batch_size` (vLLM batches them on the GPU),
    saved after every batch. Prompts that don't fit into max_model_len are skipped (empty score list)."""
    from vllm import SamplingParams

    output_df = _init_output(solutions_df)
    output_df["prompt_tokens"] = None
    tokenizer = llm.get_tokenizer()
    max_prompt_tokens = max_model_len - max_new_tokens
    params = SamplingParams(temperature=temperature, max_tokens=max_new_tokens, n=int(judge_runs), seed=seed)

    jobs = []
    for index, row in output_df.iterrows():
        final_answer = row.get("final_answer") if include_final_answer else None
        prompt = make_prompt(row["question"], row["solution_text"], final_answer, include_final_answer, answer_removal)
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        n_tokens = len(tokenizer(text, add_special_tokens=False).input_ids)
        output_df.at[index, "prompt_tokens"] = n_tokens
        if n_tokens > max_prompt_tokens:
            print(f"Skipping row {index}: prompt has {n_tokens} tokens > {max_prompt_tokens} (raise vllm.max_model_len)")
            _store(output_df, index, prompt, [])
            continue
        jobs.append((index, prompt, messages))

    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        outputs = llm.chat([messages for _, _, messages in batch], params, use_tqdm=True)
        for (index, prompt, _), output in zip(batch, outputs):
            _store(output_df, index, prompt, [completion.text for completion in output.outputs])
        output_df.to_csv(save_path, index=False)
        print(f"Saved {min(start + batch_size, len(jobs))}/{len(jobs)}")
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
        output_df = judge_df_vllm(solutions_df, llm, batch_size=int(vllm_cfg.get("batch_size", 256)), seed=int(vllm_cfg.get("seed", 0)), max_model_len=int(vllm_cfg.get("max_model_len", 4096)), **common)
        stats["vllm"] = vllm_cfg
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
