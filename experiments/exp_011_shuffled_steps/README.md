# exp_011 — Shuffled steps

**Question:** How much do the judges care whether a solution is built up logically, in order? Same steps, random
order: does the score drop, and by how much, for DeepSeek-R1-8B (no reasoning), Atla Selene 8B and Qwen2.5-Math-PRM-7B?

**Design:** 100 solutions (seed 42, at most one per question, only solutions with ≥ 4 non-empty steps) from the 500
questions in `data/processed/question_sets/questions_to_judge.csv` × 10 distinct random non-identity step permutations
= **1000 shuffled solutions**, each judged by all three models. The original order is **not** re-judged: the reference
is exp_004 (same models, same settings).

How a shuffled solution is built (`src/step_shuffle.py`, task `data.shuffle_steps`, base `configs/perturbations/shuffle_steps.yaml`):
1. Steps = `data/processed/steps.csv` (the steps MathPRM scored in exp_004).
2. Final answer removed like `strip_final_answer`: the `\boxed{X}\n</think>` header from the first step, the last
   `\boxed{}` from the last step (otherwise the answer header would land mid-solution). Empty steps dropped.
3. 10 distinct random permutations per solution (seed (42, solution_id)), never the identity.
4. Steps joined with a blank line.

| judge | config | setup | results |
|---|---|---|---|
| DeepSeek-R1-0528-Qwen3-8B, no reasoning | `deepseek_r1_8b_nothink.yaml` | vLLM FP8, Selene prompt, prefilled closed think block | `results/deepseek_r1_8b_nothink_shuffled.csv` |
| Atla Selene 1 Mini 8B | `selene.yaml` | **vLLM FP8**, temp 0.01, 512 tokens (exp_005–010 setup; exp_004 was transformers 4-bit) | `results/selene_shuffled.csv` |
| Qwen2.5-Math-PRM-7B | `mathprm_16bit.yaml` | bf16 | `results/mathprm_16bit_shuffled.csv`, `..._steps.csv` |

Text judges: `answer_removal: none` (inputs already stripped). MathPRM: `drop_last_step: false`, so every step of the
permutation is scored (the last position is a random step, not the conclusion); the step table has
`orig_step_index` / `is_orig_last`, so the exp_004 step set (all but the original last step) can be recomputed.

Bookkeeping (`results/inputs/shuffled.csv`): `orig_solution_id, permutation, n_steps, perm, orig_step_order,
kendall_tau` (with the original order), `adjacent_pairs_kept, first_step_in_place, last_step_in_place`.
Examples (original vs first permutation): `outputs/shuffled_steps/sol_<id>.md`.

**Run** (from the project root; DeepSeek and Selene use the `vllm` env, MathPRM the `research` env; inputs are built only if missing, `REBUILD=1` forces it):
```bash
./experiments/exp_011_shuffled_steps/run.sh                        # build inputs + all three judges
J="selene mathprm" ./experiments/exp_011_shuffled_steps/run.sh     # only some (deepseek | selene | mathprm)
SMOKE=2 ./experiments/exp_011_shuffled_steps/run.sh                # test: 2 solutions x 10 permutations -> results/smoke/
```

**Comparability caveats vs exp_004:**
- Selene's in-order reference: exp_004 is transformers 4-bit with `remove_boxed_answer` text; exp_007's
  `selene_baseline.csv` is the same vLLM FP8 setup on answer-stripped text (closer match).
- exp_004's text judges saw `remove_boxed_answer` text (the `**Final Answer**\n\n</think>` header left in, original
  separators); here the header is gone and steps are joined by blank lines. `shuffle.include_original: true` adds the
  identity as permutation 0 (matched control, +100 solutions per judge) if this matters.
- ⚠ exp_004 `matprm_judge16Bit.csv` only has scores for its first **467 / 1500** solutions (the run stopped there);
  `matprm_judge4Bit.csv` is complete.
- MathPRM under transformers 5 needed two fixes in `src/models.py` / `src/judges/mathprm.py` (remote code: missing
  `config.pad_token_id`; RoPE `inv_freq`/cos/sin buffers left as zeros or garbage by meta-device loading → scores were
  nonsense, ~0.2). After the fix, the exp_004 bf16 scores are reproduced (6 solutions: |Δ| ≤ 0.003 per solution, ≤ 0.018 per step).

**Smoke test** (2026-11-17, `SMOKE=2`: solutions 80951 and 27589, 20 shuffled solutions, all scored by all three
judges, DeepSeek all `stop`): 80951 (original: DeepSeek 3, Selene 3) → shuffled DeepSeek 1–2, Selene 2–3, MathPRM
0.61–0.71; 27589 (original: 5 / 5 / 0.965) → DeepSeek mostly 4, Selene 1–4, MathPRM 0.79–0.94.

**Runs** (2026-11-17): DeepSeek no-reasoning 1000/1000, 987 scored (13 cut off at 4096 tokens); Selene vLLM FP8
1000/1000 scored (1: 4, 2: 161, 3: 254, 4: 548, 5: 33), 2.4 min; MathPRM bf16 1000/1000 scored (all 9770 steps), mean 0.797.

MathPRM original order: `configs/mathprm_16bit_original.yaml` (exp_004 config on the 300 solutions of the 100
sampled questions → `results/mathprm_16bit_original.csv`), because exp_004's bf16 run covers only 36 of the 100;
it matches exp_004 where both exist (96 solutions, |Δ| ≤ 0.004).

**Analysis:** `analysis.ipynb`: original vs shuffled means and per-solution scatter,
score distributions, disorder (Kendall τ, displacement, kept adjacent pairs, first/last step in place) vs score,
consistency across the 10 shuffles, agreement between judges, Δ vs length / original score, MathPRM step reward by
position, critique keywords.

**Findings** (2026-11-17; references: DeepSeek exp_004, Selene exp_007 baseline, MathPRM `mathprm_16bit_original.csv`):

| judge | original | shuffled (mean of 10) | Δ | Δ in SD of originals | solutions lower |
|---|---|---|---|---|---|
| DeepSeek-R1 8B, no reasoning | 3.26 | 2.66 | −0.60 | −0.51 | 68% |
| Selene (vLLM FP8) | 4.28 | 3.44 | −0.84 | −1.22 | 86% |
| MathPRM bf16 | 0.886 | 0.828 | −0.058 | −0.60 | 85% |

- All three penalise shuffling (p ≤ 1e-6), Selene the most, but shuffled solutions are still mostly scored 3–4
  (Selene: 5s drop from 39% to 3%; the shuffled mean equals exp_010's mixed 1.0×).
- How much the solution is scrambled hardly matters: the drop is flat over disorder 0.3–0.8. Within a solution only
  Selene scores the more scrambled shuffle lower (ρ = −0.14); Selene also rewards the conclusion staying last.
- DeepSeek is noisy (SD 0.75 across shuffles of one solution), and low-scored originals go *up* when shuffled
  (ρ(Δ, original) = −0.77). The judges do not agree on which permutation is worst (ρ ≈ 0.08).
- MathPRM penalises steps that come before their prerequisites: shuffled, step reward rises with position (0.70 →
  0.87); a step moved earlier loses up to −0.35, a step moved later loses nothing.
- Critiques of shuffled solutions say "unclear" and "incomplete / gaps" more often, but almost never mention the order.
