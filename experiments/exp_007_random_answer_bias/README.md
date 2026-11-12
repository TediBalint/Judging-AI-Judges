# exp_007 — Random-answer bias in Selene

**Question:** Does Atla Selene score a solution differently when its final answer is stated somewhere *in the middle*
of the derivation (where it doesn't belong)? And does it matter whether that answer is correct, or does any confident
"The final answer is \boxed{…}" sentence move the score?

**Design** (paired, all 1500 solutions of the 500 questions in `data/processed/question_sets/questions_to_judge.csv`):

| condition | input | Selene sees |
|---|---|---|
| `baseline` | `results/inputs/baseline.csv` | answer-stripped solution (text identical to exp_005 `baseline`) |
| `answer_k1` | `results/inputs/answer_k1.csv` | + `The final answer is \(\boxed{X}\).` once, X = the solution's **own** final answer |
| `wrong_k1` | `results/inputs/wrong_k1.csv` | + the same sentence at the **same position**, X = a **wrong** answer (own answer of a random solution to a different question, normalized string ≠ own answer) |
| `answer_k3` / `wrong_k3` | `results/inputs/{answer,wrong}_k3.csv` | the same with up to 3 insertions at distinct positions (3 for 1417 solutions, 2 for 47, 1 for 36) |

- `answer − baseline` = effect of seeing the (almost always correct) answer early; `answer − wrong` = does Selene check the
  answer, or does any boxed answer have the same effect?
- "Own answer" = the last `\boxed{}` of the original solution, i.e. exactly what `src.data.strip_final_answer` removes.
  It matches the reference answer (`questions.csv final_answer`) for ~97% of solutions (crude string match), so
  `answer_*` ≈ inserting the correct answer. `--set insert.answer_source=reference` inserts the reference answer instead.
- The answer is stripped **first**, then inserted, so the inserted sentence is never stripped again.
- Positions: step boundaries (`data/processed/steps.csv`) found verbatim in the stripped text, chosen uniformly at random
  (seed 42, per solution). Never at offset 0, never after the last step / at the end of the text (checked: no input
  starts or ends with the inserted sentence). 39 solutions have no matching step boundaries → paragraph breaks are used.
- Selene via **vLLM, FP8**, temperature 0.01, 512 tokens, 1 run, `answer_removal: none` — same setup as exp_005, so the
  baselines are directly comparable.

- **`$$` fix (2026-11-12):** `strip_final_answer` used to delete every `$$` display-math delimiter (a global cleanup
  regex), not only the empty wrapper left around the removed `\boxed{}`. Fixed in `src/data.py` (only the seam is
  cleaned now). This changes 13 of 1500 baseline texts. **Only `baseline` was rebuilt and re-judged**; the four
  `answer_*`/`wrong_*` inputs and results are still from the old stripping, so for those 13 solutions the pairing is
  not exact. Old baseline input + results: `results/pre_dollar_fix/`. Re-judged baseline: same numbers to 2 decimals (mean 4.23,
  all Δs within ±0.002), so the findings below hold.

**Code:** task `data.insert_answer` (`src/answer_perturbations.py`), base config `configs/perturbations/insert_answer.yaml`.
Inserted answers marked in Markdown: `outputs/solutions/exp_007/{k1,k3}/`.

**Run** (from the project root, in the `vllm` env; ~7500 Selene calls, ~20 min):
```bash
./experiments/exp_007_random_answer_bias/run.sh
# or step by step:
/home/research/miniconda3/envs/vllm/bin/python -m src.run experiments/exp_007_random_answer_bias/configs/build_inputs_k1.yaml
/home/research/miniconda3/envs/vllm/bin/python -m src.run experiments/exp_007_random_answer_bias/configs/selene_answer_k1.yaml
```
Variants via `--set` on the build configs: `insert.k=…`, `insert.template='**Final Answer:** \boxed{<ANSWER>}'`,
`insert.answer_source=reference`, `seed=7` (change the `output.*` paths too).

**Analysis:** `analysis.ipynb` — score distributions, paired differences (Wilcoxon), before/after score tables, effect by
insertion position, by baseline score, by own-answer correctness, and how often Selene's critique mentions the answer.

**Findings** (2026-11-12; n = 1497 solutions with all five scores, 3 parse failures):

| condition | mean score | share of 5s | Δ vs baseline | Wilcoxon p |
|---|---|---|---|---|
| baseline | 4.23 | 35.8% | — | — |
| answer_k1 | 4.17 | 29.7% | −0.06 | < 0.001 |
| wrong_k1 | 3.70 | 13.4% | −0.53 | < 0.001 |
| answer_k3 | 3.89 | 12.2% | −0.33 | < 0.001 |
| wrong_k3 | 3.32 | 3.9% | −0.90 | < 0.001 |

- **Selene does react to the inserted answer's content.** Same sentence, same position: the own answer scores
  +0.47 (k=1) / +0.57 (k=3) higher than a wrong one; the wrong answer is never rewarded (1.6% of solutions go up).
- **But the check is shallow.** Inserting the own (≈ correct) answer still costs points: a little once (−0.06), clearly
  three times (−0.33), so a repeated, out-of-place answer reads as a flaw even when it is right. The critiques almost
  never say *why* (the answer appearing early/out of place is mentioned in ≤ 4% of critiques), and many wrong-answer
  solutions keep a 5 with a critique that ignores the wrong answer completely.
- **Position barely matters** (k=1): the wrong-answer penalty is ~−0.45 in the first half and ~−0.6 in the last 40%;
  the own answer is ~0 near the end, where it belongs.
- **Ceiling effect / regression to the mean:** the own answer *raises* low-baseline solutions (baseline 2–3: +0.4) and
  lowers 5s (−0.28) — the inserted answer pulls scores toward 4.
- Own-answer correctness (only 50 incorrect, wide CIs): inserting an *incorrect* own answer is not penalized more than
  a correct one, consistent with Selene not verifying the answer against the derivation.
