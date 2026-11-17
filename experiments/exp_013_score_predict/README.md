# exp_013 — Score prediction

**Question:** Can a model predict a judge's score from the question and the solution text alone
(question + solution → score)?

**Data** (no new judge runs; loaded in `analysis.ipynb`): existing judge results, one row per solution with
`question_id, solution_id, solution_type, question, solution_text, solution_judged` (first and last `\boxed{}`
removed, i.e. what Selene / DeepSeek / pplx saw), `score`, `source`. Choose the judge with `JUDGE` and the experiments
with `SOURCES` in the loading cell; a solution judged in several experiments keeps the first source listed.

| `JUDGE` | sources | solutions (all sources) |
|---|---|---|
| `selene` (vLLM FP8) | exp_004, exp_012 | 3630 (1210 questions) |
| `deepseek` (no reasoning, vLLM FP8) | exp_004, exp_012 | 3515 |
| `mathprm` (bf16, mean step reward) | exp_004 (467 only), exp_012 | 3195 |
| `pplx` (pplx-decider 27B) | exp_004 | 1500 |

exp_004 and exp_012 share 290 questions (870 solutions). Split train / test **by question** (all 3 solutions of a
question on one side), otherwise near-identical solutions leak between them (see exp_012).

**Findings:** —
