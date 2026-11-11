# exp_006 — Selene: transformers vs vLLM

**Question:** Can we switch Selene from `transformers` (one solution at a time) to vLLM (batched)?
How much faster is it, and do the scores stay the same?

**Data:** first 300 solutions (100 questions × 3) of the 500-question set, answer stripped like exp_005
(`answer_removal: full`), temperature 0.01, 512 new tokens, 1 run.

| condition | backend | quantization | prompt tokens |
|---|---|---|---|
| `hf_bnb4` | transformers | bitsandbytes 4-bit | double BOS (original behaviour, as in exp_004 / exp_005) |
| `hf_bnb4_single_bos` | transformers | bitsandbytes 4-bit | single BOS |
| `vllm_fp8` | vLLM | FP8 | single BOS |
| `vllm_fp8_seed1` | vLLM | FP8 | single BOS, different sampling seed |

What each comparison tells you:
- `vllm_fp8` vs `vllm_fp8_seed1`: the **noise floor**, how much scores move from sampling randomness alone.
- `hf_bnb4` vs `hf_bnb4_single_bos`: the **BOS token**. The old HF code prompts with
  `<|begin_of_text|><|begin_of_text|>…` (chat template + tokenizer both add it); vLLM adds it once.
- `hf_bnb4_single_bos` vs `vllm_fp8`: **backend + quantization** together. They can't be separated:
  vLLM >= 0.33 dropped bitsandbytes, and transformers has no FP8 path matching vLLM's.
  FP8 is native on the RTX 5070 Ti and should be closer to the original bf16 model than bitsandbytes 4-bit.

Even at temperature 0.01 sampling is not fully deterministic, so expect high but not perfect agreement
between any two setups.

**Setup (once):** vLLM pins its own torch, so it lives in a separate env, not in `research`:
```bash
conda create -n vllm python=3.12 -y
/home/research/miniconda3/envs/vllm/bin/python -m pip install vllm pandas pyyaml
# (already done on this machine; created from conda-forge with --override-channels -c conda-forge)
```

**Run** (from the project root). vLLM runs first; the first run downloads Selene (~16 GB):
```bash
./experiments/exp_006_selene_backends/run.sh                       # all four conditions (vLLM first)
./experiments/exp_006_selene_backends/run.sh --set data.limit=10   # quick check (overwrites results)
/home/research/miniconda3/envs/vllm/bin/python -m src.run experiments/exp_006_selene_backends/configs/vllm_fp8.yaml
```
Each run writes `results/<condition>.csv` plus `<condition>.stats.json` (load time, judge time, seconds per solution,
parse failures, peak GPU memory for HF).

If vLLM runs out of memory: lower `vllm.gpu_memory_utilization` or `vllm.max_model_len`, or set `vllm.kv_cache_dtype=fp8`.
Prompts longer than `max_model_len - max_new_tokens` are skipped and reported.

**Analysis:** `analysis.ipynb` — speed table, score distributions, pairwise agreement
(exact, within ±1, mean difference, quadratic weighted kappa, Spearman, identical critiques), largest disagreements.

**Decision rule (suggested):** switch to `vllm_fp8` if `hf_bnb4` vs `vllm_fp8` agrees about as well as the noise floor
(`vllm_fp8` vs `vllm_fp8_seed1`). Then re-run baselines on vLLM and don't mix vLLM scores with older HF scores.

**Findings:** _not run yet._ (A 10-solution check of `vllm_fp8`: 2.7 s judging, 0 parse failures, ~145 s first start-up.)
