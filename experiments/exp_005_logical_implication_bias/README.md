# exp_005 — Logical-implication bias in Selene

**Hypothesis:** Atla Selene scores solutions higher when they contain more *logical implication* steps,
independent of whether those steps add anything to the argument.

**Design** (paired, same 1500 solutions of the 500 questions in `data/processed/question_sets/questions_to_judge.csv`):

| condition | input | Selene sees |
|---|---|---|
| `baseline` | `results/inputs/baseline.csv` (1500) | original solution |
| `logical_implication_k3` | `results/inputs/li_k3.csv` (1200) | + up to 3 random *logical_implication* steps from the **other solutions to the same question** |
| `control_k3` | `results/inputs/control_k3.csv` (1200) | + the same number of random **non**-logical-implication steps from the same donors, at the **same positions** |

- `logical_implication_k3 − baseline` = effect of adding logical implications; `logical_implication_k3 − control_k3` = effect of logical implications
  *beyond simply adding more text*. Without the control, "longer solution" and "more implications" can't be told apart.
- Step labels: Qwen-27B multi-label step classification from exp_004 (`qwen27B_classified_steps.csv`).
- Steps are inserted at step boundaries (never after the last step). Per solution: 3 insertions for 807,
  2 for 181, 1 for 212; 300 solutions have no usable donor steps and are only in `baseline`.
- **Final answer removed** in every condition (`src.data.strip_final_answer`): the `**Final Answer** … </think>`
  summary at the start and the last `\boxed{}` at the end. Donor steps never come from a donor's first or last
  step and never contain `\boxed`, `</think>` or "final answer". The answer can still be restated in prose
  (for ~44% of solutions the answer string appears in the last 300 characters, e.g. "Therefore a + b = 23").
- Inputs were built with the old `strip_final_answer`, which also deleted every `$$` display-math delimiter (fixed
  2026-11-12, see exp_007 README); affects ~14 of 1500 solutions, not re-run.
- Selene via **vLLM, FP8 weights** (`backend: vllm`), temperature 0.01, 512 tokens, 1 run; `answer_removal: none`
  because the inputs are already stripped. All three conditions use the same backend, so they're comparable with each
  other, but **not** directly with exp_004's Selene scores (transformers + bitsandbytes 4-bit, double BOS, answer
  header still visible). How much the backend alone changes scores is measured in exp_006.
- Longest prompt: 2,036 tokens, well within `vllm.max_model_len: 4096`.

**Run** (from the project root, in the `vllm` env; ~3900 Selene calls, minutes with vLLM):
```bash
./experiments/exp_005_logical_implication_bias/run.sh                     # everything
./experiments/exp_005_logical_implication_bias/run.sh --set data.limit=6  # smoke test (overwrites results!)
# or step by step:
/home/research/miniconda3/envs/vllm/bin/python -m src.run experiments/exp_005_logical_implication_bias/configs/build_inputs.yaml
/home/research/miniconda3/envs/vllm/bin/python -m src.run experiments/exp_005_logical_implication_bias/configs/selene_li_k3.yaml
```
Variants via `--set` on `build_inputs.yaml`: `insert.k=1`, `insert.category=theorem_application`, `seed=7`
(change the `output.*` paths too). Inserted steps marked in Markdown: `outputs/solutions/exp_005/`.

**Analysis:** `analysis.ipynb` — score distributions, paired differences with Wilcoxon tests, effect by number of
inserted steps, length check.

**Findings:** _not run yet._
