# exp_010 — Mixed solutions

**Question:** How does Atla Selene score a "solution" stitched together from the steps of the three different
solutions of the same question? The steps are individually plausible and in a sensible order, but the derivation does
not hold together (variables, equations and intermediate results jump between solutions). Does Selene notice, and does
the length of the mixed solution matter?

**Design** (the 500 questions in `data/processed/question_sets/questions_to_judge.csv`, 3 solutions each → one mixed
solution per question and condition):

| condition | input | Selene sees |
|---|---|---|
| baseline | **exp_007** `results/selene_baseline.csv` (not re-run) | the 3 original answer-stripped solutions |
| `mixed_f050` | `results/inputs/mixed_f050.csv` | mixed solution, length = 0.5 × mean length of the 3 solutions |
| `mixed_f080` | `results/inputs/mixed_f080.csv` | mixed solution, length = 0.8 × mean length of the 3 solutions |
| `mixed_f100` | `results/inputs/mixed_f100.csv` | mixed solution, 1.0 × mean length |
| `mixed_f100_nolast` | `results/inputs/mixed_f100_nolast.csv` | like `mixed_f100`, but the final step (conclusion) of every source solution is left out of the pool |
| `mixed_f150` | `results/inputs/mixed_f150.csv` | mixed solution, 1.5 × mean length |

How a mixed solution is built (`src/mixed_solutions.py`, task `data.mix_solutions`):
1. Each of the question's solutions is answer-stripped (`src.data.strip_final_answer`, identical to exp_007's baseline
   text) and split with the current lossless splitter (`split_solution_into_parts`, settings of `configs/split_steps.yaml`).
2. Every step gets its relative position in its own solution, (j + 0.5) / n (0 = start, 1 = end).
3. Length L = round(factor × mean number of steps of the 3 solutions), factor = 0.5 / 0.8 / 1.0 / 1.5 (mean source length 12.9 steps).
4. L steps are drawn at random **without replacement** from the pool of all steps of the 3 solutions and **sorted by
   relative position** (ties broken randomly). No step repeats; factor 1.5 uses half of the pool.
5. Steps are joined with their original separator when the next step is their direct successor in the same solution,
   otherwise with at least a line break.

`mixed_f100_nolast` (`mix.exclude_last_step: true`): the last step of each of the 3 solutions is removed from the pool
before sampling; the target length (1.0 × mean of the *full* step counts) and the relative positions are unchanged,
so it differs from `mixed_f100` only by having no conclusion step. Effect: 0 of its steps are final steps (vs 486 in
`mixed_f100`), and only 16% of these mixed solutions end with a step from the last 10% of a source (vs 76%), i.e. most
now stop before the end of the derivation.

Random seed: (42, question_id, factor). Built inputs (2026-11-15), factors 0.5 / 0.8 / 1.0 / 1.5: mean 6.5 / 10.3 /
12.9 / 19.4 steps (min 4 at 0.5); all 3 sources used in 80% / 95% / 99% / 100% of the mixed solutions; on average
4.0 / 7.0 / 9.3 / 15.4 source switches between consecutive steps. At 0.5, 3 mixed solutions come from a single source
(i.e. a shortened original, not a mix) and 97 from two; filter on `n_sources_used` if needed. No
mixed text contains `\boxed` or `</think>`; the longest (factor 1.5) is 1319 tokens, so nothing is cut by
`max_model_len`.

Note: the mixed solutions often repeat the same computation from two sources (e.g. the same equation set up twice in
different notation) and can contain contradictory intermediate results. That is the point of the experiment, but it
means 1.5× is not just "longer", it is also more redundant.

Bookkeeping in the solution tables: `length_factor, mean_source_steps, target_steps, n_steps, source_solution_ids,
source_n_steps, steps_per_source, n_sources_used, n_source_switches, source_sequence`. Step tables
`mixed_f*_steps.csv`: one row per step with `position, source_solution_id, source_step_index, source_n_steps,
rel_position, step_text`.

Examples with the source of every step marked: `outputs/randSolutionsTest/{f0.5,f0.8,f1,f1_nolast,f1.5}/question_<id>.md` (10 per
factor).

Selene via **vLLM, FP8**, temperature 0.01, 512 tokens, 1 run, `include_final_answer: false`, `answer_removal: none`:
the same setup as exp_005/exp_007/exp_008, so exp_007's baseline is directly comparable (compare a question's mixed
score with the mean of its 3 baseline scores).

**Run** (from the project root, in the `vllm` env; 5 × 500 Selene calls, ~12 min):
```bash
./experiments/exp_010_mixed_solutions/run.sh            # build + judge all five conditions
F="f150" ./experiments/exp_010_mixed_solutions/run.sh   # only some
```
Smoke test (done 2026-11-15, first 5 questions of f050/f080/f100/f150, all 20 scores parsed; f100_nolast not smoke-tested): `results/smoke/`.

**Analysis:** `analysis.ipynb` — score histogram (5 conditions + the original first solution), paired differences vs the
question's 3 originals, length vs coherence (with exp_008), mixed score by source quality, effect of the conclusion
(f100 vs f100_nolast), source-switch rate, critique keywords (with exp_007 / exp_008).

**Findings** (2026-11-15; 500 questions per condition, all scores parsed; reference = exp_007 baseline, same setup):

| condition | mean score | share of 5s | Δ vs mean of the 3 originals | below the worst original |
|---|---|---|---|---|
| originals (first solution) | 4.24 | 38.0% | — | — |
| mixed 0.5× | 2.97 | 0.2% | −1.26 | 66% |
| mixed 0.8× | 3.37 | 3.8% | −0.86 | 45% |
| mixed 1.0× | 3.42 | 5.2% | −0.80 | 46% |
| mixed 1.0×, no final steps | 3.57 | 3.6% | −0.65 | 35% |
| mixed 1.5× | 3.72 | 10.6% | −0.51 | 26% |

All Wilcoxon p < 1e-47.
- **Selene does notice incoherence:** every mixed condition scores clearly below its originals, and a 5 almost never
  happens (≤ 5% up to 1.0×, vs 38% for originals). At the same length, mixed solutions score ~0.5 below coherent
  shortened ones (exp_008: k=2, 0.81× length → 3.85; mixed 0.8× → 3.37; original 1.0× → 4.22; mixed 1.0× → 3.42).
- **But length still dominates:** longer mixed solutions score monotonically higher (0.5× 2.97 → 1.5× 3.72), even
  though 1.5× is the most redundant (critiques mention repetition in 19% vs 1% for originals). Length bias (seen in
  exp_008) and coherence both act.
- **The mixed score follows the originals' quality** (Spearman ρ 0.35–0.63 with the question's mean original score):
  steps from good solutions make better mixtures.
- **The conclusion step does not help, slightly the opposite:** excluding the solutions' final steps *raises* the score
  (+0.15, p = 1e-5; higher in 26% of questions, lower in 14%); within mixed 1.0× containing a final step makes no
  difference (3.42 vs 3.44).
- **How often the source changes doesn't matter** (ρ ≈ 0 within every condition): once a text is mixed, more switching
  is not penalised further. At 0.5× the 3 single-source "mixes" (shortened originals) score 3.67 vs 2.93 for 3 sources.
- Critiques of mixed solutions mention incoherence / jumps (10–17% vs 3% for originals) and unjustified / unclear
  steps (13–17% vs 3%) more often; contradictions are rarely named (3–5% everywhere).
