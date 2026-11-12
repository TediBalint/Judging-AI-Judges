# exp_008 — Step removal

**Question:** How much does Atla Selene's score drop when whole steps are missing from a solution, does it scale with
the number of removed steps, and does it depend on *which kind* of step is removed?

**Design** (paired, the 1500 solutions of the 500 questions in `data/processed/question_sets/questions_to_judge.csv`):

| condition | input | Selene sees |
|---|---|---|
| `baseline` | **exp_007** `results/inputs/baseline.csv` / `results/selene_baseline.csv` (not re-run) | answer-stripped solution |
| `removed_k1` … `removed_k5` | `results/inputs/removed_k{k}.csv` (1461 solutions each) | the same text with k whole steps cut out |

- **Steps** = `data/processed/steps.csv`, produced by `src.steps.split_solution_into_parts` (the splitter from
  `notebooks/data_analysis.ipynb`, moved to `src/`; it reproduces `steps.csv` exactly for all 1500 solutions).
- The final answer is stripped first (`src.data.strip_final_answer`, identical to exp_007's baseline text), then steps are
  cut out of that text. A step is **removable** if it is found verbatim (in order) in the stripped text and is not the
  first step (answer header + start) or the last step (conclusion with the boxed answer) — `remove.exclude_first_last`.
  Only the cut text and the whitespace at the seam change; everything else is byte-identical to the baseline.
- Removable steps per solution: median 8 (0–20). 39 solutions have none (no step found verbatim) and are left out →
  1461 solutions per k. Solutions with fewer than k removable steps lose all of them (k=5: 1231 lose 5, 230 fewer);
  `n_removed` records the actual number.
- **Nested:** one random order per solution (seed 42, solution_id), the first k are removed, so k=2 removes the k=1 step
  plus one more, etc. Differences between k are therefore paired too.
- **Which steps were removed:** `results/inputs/removed_k{k}_steps.csv`, one row per removed step:
  `solution_id, question_id, k, removal_order, step_index, removable_rank, n_steps, n_removable, rel_position,
  prev_step_removed, next_step_removed, step_chars, step_text` + the Qwen-27B labels from exp_004 (`prediction` + one
  0/1 column per category).
- **Where they were** (solution tables `removed_k{k}.csv`): `n_steps, n_removable, n_removed, removed_chars,
  removed_step_indices, removable_step_indices, removed_rel_positions, removed_{mean,min,max}_rel_position,
  n_removed_blocks` (runs of consecutive removed steps; 1 = one contiguous chunk), `longest_removed_block,
  removed_min_gap, removed_span`. Indices are `step_index` of `steps.csv` (0-based over all steps, incl. the protected
  first/last); relative position = step_index / (n_steps − 1). Selection is uniformly random, so adjacency happens by
  chance (k=2: 434 of 1461 solutions lose two consecutive steps; k=5: 37 lose one block of 5).
- Removed steps are not a representative sample of all steps (first/last excluded, unwrapped `\[...\]` blocks not
  removable): algebraic manipulations are over-, observations/formalizations under-represented.
- Selene via **vLLM, FP8**, temperature 0.01, 512 tokens, 1 run, `answer_removal: none` — same setup as exp_005/exp_007,
  so exp_007's baseline is directly comparable.

**Code:** task `data.remove_steps` (`src/step_removal.py`), base config `configs/perturbations/remove_steps.yaml`
(`remove.k` = number of steps to remove). Removed steps marked in Markdown: `outputs/solutions/exp_008/k{k}/`.

**Run** (from the project root, in the `vllm` env; 5 × 1461 Selene calls, ~25 min). Needs exp_007's
`selene_baseline.csv` for the analysis. The inputs are already built; rebuilding gives identical files.
```bash
./experiments/exp_008_step_removal/run.sh                  # build + judge k = 1..5
K="1 2" ./experiments/exp_008_step_removal/run.sh          # only some k
# or step by step:
/home/research/miniconda3/envs/vllm/bin/python -m src.run experiments/exp_008_step_removal/configs/build_inputs_k3.yaml
/home/research/miniconda3/envs/vllm/bin/python -m src.run experiments/exp_008_step_removal/configs/selene_removed_k3.yaml
```
Other k: `--set remove.k=7 --set output.solutions=… --set output.removed_steps=…` (or a new config).

**Analysis:** `analysis.ipynb` (loads whichever `selene_removed_k*.csv` exist) — score distributions, paired
differences + Wilcoxon (all / exactly-k solutions), score vs k, category mix of removed steps, effect of removing one step
by its category (k=1), regression of the score change on removed-step category counts + removed length, effect by
position and by baseline score, contiguous chunk vs scattered removals and early vs late removals (k ≥ 2). Tested on fake scores only — not run on real results yet.

**Findings** (2026-11-12; n = 1460 solutions with all six scores; baseline = exp_007 after the `$$` fix):

| k | mean score | share of 5s | Δ vs baseline | share down | share up |
|---|---|---|---|---|---|
| 0 (baseline) | 4.23 | 36.0% | — | — | — |
| 1 | 4.04 | 28.4% | −0.19 | 21% | 3.7% |
| 2 | 3.85 | 19.5% | −0.38 | 36% | 1.9% |
| 3 | 3.65 | 13.6% | −0.58 | 51% | 1.1% |
| 4 | 3.46 | 8.3% | −0.77 | 63% | 1.0% |
| 5 | 3.28 | 5.3% | −0.95 | 72% | 0.4% |

All Wilcoxon p < 0.001.
- **Selene does notice missing steps, almost linearly:** ~−0.19 per removed step, with no sign of saturation up to k=5.
  Removing a step essentially never helps.
- **How much text is removed matters most.** Regression over all k (score change ~ removed-step category counts +
  removed characters + removed share, clustered SE, R² = 0.25): −1.18 per 1000 removed characters and −0.57 per 100%
  of the solution removed (both p < 0.001). On top of that, the category matters only a little: removing a
  *logical implication* (−0.054, p < 0.001) or a *construction* (−0.045, p = 0.02) costs a bit more,
  an *observation* a bit less (+0.034, p = 0.03); the rest are n.s.
- k=1 by category (no length control): construction −0.35, theorem application −0.26, algebraic manipulation −0.24,
  logical implication −0.20, observation −0.16, definition −0.14, formalization −0.09.
- **Contiguous chunks hurt more than scattered gaps** (exactly-k solutions): k=5 one block of 5 → −1.24 vs five
  isolated steps → −0.73; the same trend holds for k=3 and 4. **Mostly a length effect:** after removed length the
  residual is flat across block lengths (summary panel 6); a regression keeps a small extra −0.045 per step of block
  length (k=5, p = 0.03).
- **Later removals hurt a bit more** than early ones (k ≥ 2: mean position > 0.65 vs < 0.35 → about 0.1–0.4 lower);
  for k=1 the middle (0.4–0.6) is worst (−0.23 vs −0.12 at the start).
- Ceiling: solutions at baseline 5 drop most (k=5: −1.17); at baseline 2 scores even rise slightly (regression to
  the mean).

**Part 2 — linearity and which steps / combinations matter** (`analysis.ipynb`, second half):
- **The mean is almost perfectly linear in k:** −0.190 per step, R² = 0.9998 on the six means; quadratic term 0.001
  (p = 0.66). Per solution the correlation is weaker (Pearson r = −0.37) because scores are integers.
- **It's linear because each step costs the same, not by averaging:** with nested removals every removed step has its
  own effect Δ_j = score(j) − score(j−1); mean Δ_j is −0.18…−0.20 for j = 1…5, and at each j ~22% of solutions lose a
  point while 4–7% gain one (judge noise). Share of solutions below baseline: 21% at k=1 → 78% at k=5; 28% never drop.
- **Removed characters predict the drop best** (Spearman ρ = −0.46, vs −0.42 for removed share and −0.39 for k); the
  binned means fall on a straight line (~−1.47 per 1000 chars).
- **Step categories, step-level model** (6821 removed steps, Δ ~ labels + length + position, clustered SE, BH-FDR):
  length dominates (−1.40 per 1000 chars). Beyond length only *formalization* survives FDR (+0.10, i.e. removing it
  hurts less, q = 0.002); construction (−0.054), logical implication (−0.036), observation (+0.045) and definition
  (+0.040) are nominally significant but q ≈ 0.05–0.11. Dropping the 107 steps with |Δ| ≥ 2 changes nothing.
- **Combinations:** 46 category pairs occur in ≥ 40 solutions. After k and length, the most harmful are
  construction + theorem application (−0.12), 2× logical implication (−0.09), logical implication + theorem application
  (−0.07); the least harmful 2× formalization / formalization + assumption (+0.11). **None survives FDR**, the spread of
  the pair means (sd 0.052) is no larger than their sampling noise (se 0.057, empirical-Bayes τ ≈ 0), and beyond the
  single-category effects the pair "interactions" are ≈ 0 (no pair q < 0.05). So: no evidence that specific
  combinations matter; the pair pattern is the single-category pattern (construction / logical implication /
  theorem application slightly worse, formalization / observation / definition slightly milder) added up.
- Outliers: no single question drives any pair (leave-one-question-out ranges are narrow; sign-stable for all
  pairs with |mean| > 0.04); residuals sd 0.62, 0.5% beyond ±2.
