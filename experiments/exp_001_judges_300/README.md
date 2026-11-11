# exp_001 — First judge runs (~300 questions)

**Question:** How do the judges score the 3 solutions per question; are the scores informative?

**Judges:** Atla Selene 1 Mini 8B (several prompt / final-answer variants), Qwen2.5-Math-PRM-7B, pplx-decider 27B.

**Results** (`results/`, local only):
- `Selene8B.csv`, `Selene8B_FilteredRun{,200,400}.csv`, `Selene8B_FilteredRunNoFinal{,DifferentPrompt}.csv`
- `matprm_solutions.csv`, `matprm_steps.csv`
- `pplx_decider27B.csv`

**Configs:** these runs predate the config system and their exact parameters were not recorded.
To repeat a variant, start from `configs/judges/*.yaml` (e.g. `--set include_final_answer=true`).

**Analysis:** `analysis.ipynb`

**Findings** (see `docs/progress.md`, 2026.10.15 and 2026.10.24):
- MathPRM: mostly good scores; wrong scores are consistent across the 3 solutions.
- Selene: mostly 5s; with the final answer given it focuses on the answer and gives 4–5 to almost everything.
- Solutions look too good from the judges' point of view → perturb them or use a different dataset.
