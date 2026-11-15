# exp_009 — Step classification with 11 LLMs (vLLM + Ollama, new splitter)

**Question:** How do different LLMs label the same solution steps (multi-label, exp_002 prompt and categories), and
how much do they agree? Steps come from the new lossless splitter (`src.steps.split_solution_into_parts`).

**Data:** the 1500 solutions of the 500 questions in `data/processed/question_sets/questions_to_judge.csv`, split
into `data/processed/steps_v2.csv` (`configs/split_steps.yaml`, 21.2k steps); the ~19.7k non-header steps are classified.
The answer header before `</think>` (`is_header`) is skipped.

| config | model (HF repo) | weights | notes |
|---|---|---|---|
| `qwen35_9b` | `Qwen/Qwen3.5-9B` | FP8 on load, ~11 GB | thinking off |
| `deepseek_r1_8b` | `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` | FP8 on load, ~9 GB | always thinks; up to 3072 tokens, labels after `</think>`, T=0.6 |
| `gptoss_20b` | `openai/gpt-oss-20b` | MXFP4, ~13.8 GB | reasoning effort low, labels from the `final` channel |
| `gemma4_26b` | `RedHatAI/gemma-4-26B-A4B-it-NVFP4` | NVFP4, ~15.3 GB text-only | thinking off; `cpu_offload_gb: 3` |
| `qwen38_27b` | `RedHatAI/Qwen3.8-27B-INT4` | INT4 (W4A16), ~17.7 GB text-only | thinking off; `cpu_offload_gb: 5.5` |
| `phi4_mini` | `microsoft/Phi-4-mini-instruct` | BF16, ~7.7 GB | |
| `nemotron3_nano_4b` | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | BF16, ~8 GB | hybrid Mamba; thinking off; often lists (almost) all categories |
| `falcon_h1_3b` | `tiiuae/Falcon-H1-3B-Instruct` | BF16, ~6.3 GB | hybrid Mamba; `max_num_seqs: 64` |
| `llama31_8b` | `unsloth/Llama-3.1-8B-Instruct` (ungated mirror of meta-llama's) | FP8 on load, ~8.5 GB | |
| `ministral3_8b` | `mistralai/Ministral-3-8B-Instruct-2512` | FP8 (repo's own), ~10 GB | vision encoder off |
| `olmo3_7b` | `allenai/Olmo-3-7B-Instruct` | FP8 on load, ~7.5 GB | |

The two big models do not fit in the 16 GB VRAM, so part of their weights is kept in CPU RAM (slower, and needs
enough WSL memory: raise `memory=` in `.wslconfig` if they get OOM-killed).

**Note:** gemma4_26b, gptoss_20b and qwen38_27b actually run via Ollama (see their configs); qwen38_27b needs the
Ollama server started with `OLLAMA_NUM_PARALLEL=1` (otherwise llama-server is OOM-killed), the other two run fine with 4.

**Run** (from the project root; resumable, each model in its own process, logs in `results/<model>.log`):
```bash
nohup bash experiments/exp_009_step_classification_vllm/run.sh > experiments/exp_009_step_classification_vllm/results/run_vllm.out 2>&1 &   # 8 vLLM models, ~1 h
bash experiments/exp_009_step_classification_vllm/run.sh gptoss_20b    # Ollama, ~2-3 h
bash experiments/exp_009_step_classification_vllm/run.sh gemma4_26b    # Ollama, ~2-3 h
bash experiments/exp_009_step_classification_vllm/run.sh qwen38_27b    # Ollama, ~6 h
SMOKE=5 bash experiments/exp_009_step_classification_vllm/run.sh ...    # test on the first 5 solutions (results/smoke/)
```
For Ollama models `run.sh` restarts the server with `OLLAMA_NUM_PARALLEL` = the config's `ollama.parallel` and stops it
afterwards. Reasoning is off for all models: `enable_thinking: false` / `think: false`; deepseek_r1_8b gets a prefilled
one-line think block; gpt-oss (whose reasoning Ollama cannot switch off) gets a hand-written harmony prompt that starts
the answer in the `final` channel (`classifier.raw_prompt`).

**Results** (`results/`, local only): `<model>_steps.csv` (per step: `prediction`, `response`, `status` =
ok | no_label | no_answer | too_long, `output_tokens`, 0/1 per category), `<model>_solution_features.csv` (category
counts per solution), `<model>_steps.stats.json` (speed, status counts).

**Findings:** —
