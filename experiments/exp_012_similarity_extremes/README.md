# exp_012 — Similar vs dissimilar solutions: does the judges' agreement follow?

**Question:** When the 3 solutions of a question are nearly identical, do the judges give them (nearly) the same
score? And when they are very different, do the scores spread out? I.e. does solution similarity (exp_003 embeddings)
drive within-question score similarity, per judge?

**Question set** (`configs/build_question_set.yaml`, task `data.similarity_question_sets`, `src/question_sets.py`):
by exp_003's voyage-4-nano per-question mean pairwise solution similarity (`scores_vayagenano.csv`, 32761 questions
with 3 solutions), the **500 least similar** (avg similarity 0.770–0.936) and the **500 most similar** (0.9966–1.0042)
questions → `results/inputs/question_set.csv` (`question_id, avg_similarity, similarity_group, similarity_rank`).
No most-similar question has two textually identical solutions. 290 of the least-similar questions are also in the
exp_004 set (which used voyage + bge-M3), none of the most-similar ones.

**Judges** (3000 solutions each, all exp_004 settings, final answer hidden):
| judge | config | setup | results |
|---|---|---|---|
| Atla Selene 1 Mini 8B | `selene_vllm.yaml` | vLLM FP8, T = 0.01, 512 tokens, `answer_removal: boxed` | `results/selene_vllm_judge.csv` |
| DeepSeek-R1-0528-Qwen3-8B, no reasoning | `deepseek_r1_8b_nothink.yaml` | vLLM FP8, Selene prompt, prefilled closed think block | `results/deepseek_r1_8b_nothink_judge.csv` |
| Qwen2.5-Math-PRM-7B | `mathprm_16bit.yaml` | bf16, steps.csv, last step not scored | `results/mathprm_16bit_judge.csv`, `mathprm_16bit_steps.csv` |

**Run** (from the project root; Selene and DeepSeek in the `vllm` env, MathPRM in `research`):
```bash
./experiments/exp_012_similarity_extremes/run.sh                      # question set + all three judges
J="selene mathprm" ./experiments/exp_012_similarity_extremes/run.sh   # only some (selene | deepseek | mathprm)
SMOKE=6 ./experiments/exp_012_similarity_extremes/run.sh              # test: first 6 solutions -> results/smoke/
```
Smoke test (2026-11-17, 6 solutions per judge): all scored, DeepSeek all `stop`.

**Runs** (2026-11-17): Selene 3000/3000 scored; DeepSeek 2887/3000 (96 cut off at 4096 tokens, 3 prompts > 2048
tokens skipped, ~14 unparsable); MathPRM 3000/3000. Reproduction on the exp_004 overlap: MathPRM |Δ| ≤ 0.008, Selene
82% identical (noise floor 88%), DeepSeek 50% (T = 0.6 sampling).

**Analysis:** `analysis.ipynb`: within-question SD least vs most (bar plot), score histograms per group, spread vs
similarity, difficulty control (OLS), agreement between judges on which questions spread, length differences, score
level by group.

**Findings** (mean similarity: least 0.9225, most 0.9981):

| judge | mean within-question SD, least → most | all 3 equal, least → most | p |
|---|---|---|---|
| Selene | 0.37 → 0.25 | 41% → 59% | 7e-6 |
| DeepSeek | 0.95 → 0.71 | 11% → 20% | 1e-11 |
| MathPRM | 0.059 → 0.042 | — | 2e-12 |

- Similar solutions get more similar scores from all three judges (−25–31% SD), also at equal difficulty.
- But near-identical solutions still get different scores often (Selene 41%, DeepSeek 80% of questions), and the
  judges don't agree which questions have spread-out scores (ρ 0.01–0.20): most of the spread is judge noise.
- No gradient inside the dissimilar group (ρ ≈ 0); larger length differences give slightly larger score differences
  for near-identical solutions (MathPRM, DeepSeek).
- DeepSeek rates the most-similar questions +0.79 higher at equal difficulty (MathPRM +0.04, Selene 0); possibly
  because converging samples are more often correct (not checkable without correctness labels).
