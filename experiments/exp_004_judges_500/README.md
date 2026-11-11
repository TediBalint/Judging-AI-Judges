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

`mathprm_4bit.yaml` is reconstructed: the old script only had the bf16 version, so the 4-bit run's exact settings are a best guess.

```bash
python -m src.run experiments/exp_004_judges_500/configs/selene.yaml
# quick test on 6 solutions, written elsewhere so the real results are untouched:
python -m src.run experiments/exp_004_judges_500/configs/selene.yaml --set data.limit=6 --set output.solutions=outputs/smoke/selene.csv
```
⚠ Re-running a judge config overwrites its result CSV (the step classifier resumes instead).

**Analysis:** `analysis.ipynb` (main analysis notebook)

**Findings** (see `docs/progress.md`, 2026.10.24): MathPRM scores 0.6–1.0; pplx-decider mostly 3–4; Selene without the final answer gives many low scores.
