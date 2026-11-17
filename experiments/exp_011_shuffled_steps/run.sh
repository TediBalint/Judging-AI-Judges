#!/usr/bin/env bash
# exp_011: shuffled steps. From the project root:
#   ./experiments/exp_011_shuffled_steps/run.sh                       # build inputs + all three judges
#   J="selene mathprm" ./experiments/exp_011_shuffled_steps/run.sh    # only some judges (deepseek | selene | mathprm)
#   SMOKE=2 ./experiments/exp_011_shuffled_steps/run.sh               # test: 2 solutions x 10 permutations -> results/smoke/
# The original order is NOT judged here: it's exp_004 (same models, same settings).
# DeepSeek and Selene run in the `vllm` env (vLLM, FP8), MathPRM in the `research` env.
# ⚠ A judge run overwrites its result CSV.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-/home/research/miniconda3/envs/research/bin/python}"
VLLM_PY="${VLLM_PY:-/home/research/miniconda3/envs/vllm/bin/python}"
E=experiments/exp_011_shuffled_steps
SMOKE=${SMOKE:-}
if [ -n "$SMOKE" ]; then
  R=$E/results/smoke
  build=(--set "shuffle.n_solutions=$SMOKE" --set "output.solutions=$R/inputs/shuffled.csv" --set "output.steps=$R/inputs/shuffled_steps.csv" --set examples_dir=shuffled_steps_smoke)
  data=(--set "data.solutions=$R/inputs/shuffled.csv")
else
  R=$E/results
  build=(); data=()
fi
mkdir -p "$R"
# inputs are built only once (deterministic, but never overwrite what was already judged); REBUILD=1 forces it
if [ -n "$SMOKE" ] || [ -n "${REBUILD:-}" ] || [ ! -f "$R/inputs/shuffled.csv" ]; then
  "$PY" -m src.run $E/configs/build_inputs.yaml "${build[@]}" || exit 1
fi
for j in ${J:-deepseek selene mathprm}; do
  case $j in
    deepseek) py=$VLLM_PY; cfg=deepseek_r1_8b_nothink; out=$R/deepseek_r1_8b_nothink_shuffled.csv; extra=() ;;
    selene)   py=$VLLM_PY;      cfg=selene;                 out=$R/selene_shuffled.csv;                 extra=() ;;
    mathprm)  py=$PY;      cfg=mathprm_16bit;          out=$R/mathprm_16bit_shuffled.csv
              extra=(--set "output.steps=${out%.csv}_steps.csv")
              [ -n "$SMOKE" ] && extra+=(--set "data.steps=$R/inputs/shuffled_steps.csv") ;;
    *) echo "unknown judge $j"; continue ;;
  esac
  [ -n "$SMOKE" ] && extra+=("${data[@]}" --set "output.solutions=$out")
  echo "=== $j -> $out"
  "$py" -m src.run $E/configs/$cfg.yaml "${extra[@]}" 2>&1 | tee "${out%.csv}.log" || echo "!!! $j failed (see ${out%.csv}.log)"
done
