# exp_004 — Judges + step features on 500 questions

**Question:** Which solution features (step categories, length, …) explain the judges' scores?

**Question set:** `data/processed/question_sets/questions_to_judge.csv` (500 questions, from exp_003). All runs: final answer hidden (`include_final_answer: false`).

**Runs** (`configs/`):
| config | what | results |
|---|---|---|
| `selene.yaml` | Atla Selene 1 Mini 8B, 4-bit | `selene_judge.csv` |
| `mathprm_16bit.yaml` | Qwen2.5-Math-PRM-7B, bf16 | `matprm_judge16Bit.csv`, `matprm_steps16Bit.csv` |
| `mathprm_4bit.yaml` | Qwen2.5-Math-PRM-7B, 4-bit | `matprm_judge4Bit.csv`, `matprm_steps4Bit.csv` |
| `pplx_decider.yaml` | pplx-decider:27b (Ollama) | `pplx_decider27B_judge.csv` |
| `step_classifier_qwen27b.yaml` | step categories, qwen3.8:27b | `qwen27B_classified_steps.csv`, `qwen27B_solution_features.csv` |
| `deepseek_r1_8b_nothink.yaml` | DeepSeek-R1-0528-Qwen3-8B (vLLM, FP8), Selene prompt, reasoning skipped (prefilled closed think block) | `deepseek_r1_8b_nothink_judge.csv` |
| `deepseek_r1_8b_think.yaml` | same model with reasoning (up to 14336 new tokens, score parsed after `</think>`) | `deepseek_r1_8b_think_judge.csv` |

`mathprm_4bit.yaml` is reconstructed: the old script only had the bf16 version, so the 4-bit run's exact settings are a best guess.

```bash
python -m src.run experiments/exp_004_judges_500/configs/selene.yaml
# quick test on 6 solutions, written elsewhere so the real results are untouched:
python -m src.run experiments/exp_004_judges_500/configs/selene.yaml --set data.limit=6 --set output.solutions=outputs/smoke/selene.csv
```
DeepSeek (vLLM env; both modes, or one of them; `SMOKE=5` = test on 5 solutions into `outputs/smoke/`):
```bash
bash experiments/exp_004_judges_500/run_deepseek.sh            # nothink (~20 min) then think (~20 h)
bash experiments/exp_004_judges_500/run_deepseek.sh nothink
```
The DeepSeek judge results also store `output_tokens`, `finish_reasons` ("length" = cut off) and the full
`responses`. Its tokenizer needs `model.tokenizer_class: PreTrainedTokenizerFast` (the repo's LlamaTokenizerFast
drops every space/newline in transformers 5).

⚠ Re-running a judge config overwrites its result CSV (the step classifier resumes instead).

DeepSeek no-reasoning run (2026-11-17): 1500 solutions in ~19 min, mean 471 output tokens; 1440 scored
(1: 183, 2: 346, 3: 253, 4: 469, 5: 189). Unscored: 54 cut off at 4096 tokens (the model starts re-solving the
problem), 6 without any score. Scores were re-parsed from the saved responses after a parser fix (score on the line
after `**Result:**`): `python -c "from src.judges.selene import reparse_results; reparse_results('experiments/exp_004_judges_500/results/deepseek_r1_8b_nothink_judge.csv')"`.

**Analysis:** `analysis.ipynb` (main analysis notebook; includes DeepSeek in the judge comparison charts)

**Findings** (see `docs/progress.md`, 2026.10.24): MathPRM scores 0.6–1.0; pplx-decider mostly 3–4; Selene without the final answer gives many low scores.
