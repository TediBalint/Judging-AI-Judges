#!/usr/bin/env bash
# exp_012: judges on the 500 least / 500 most similar questions. From the project root:
#   ./experiments/exp_012_similarity_extremes/run.sh                    # question set + all three judges
#   J="selene mathprm" ./experiments/exp_012_similarity_extremes/run.sh # only some (selene | deepseek | mathprm)
#   SMOKE=6 ./experiments/exp_012_similarity_extremes/run.sh            # test: first 6 solutions -> results/smoke/
# Selene and DeepSeek run in the `vllm` env (vLLM FP8), MathPRM in the `research` env.
# ⚠ A judge run overwrites its result CSV.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-/home/research/miniconda3/envs/research/bin/python}"
VLLM_PY="${VLLM_PY:-/home/research/miniconda3/envs/vllm/bin/python}"
E=experiments/exp_012_similarity_extremes
SMOKE=${SMOKE:-}
R=$E/results; [ -n "$SMOKE" ] && R=$E/results/smoke
mkdir -p "$R"
"$PY" -m src.run $E/configs/build_question_set.yaml || exit 1
for j in ${J:-selene deepseek mathprm}; do
  case $j in
    selene)   py=$VLLM_PY; cfg=selene_vllm;            out=$R/selene_vllm_judge.csv;            extra=() ;;
    deepseek) py=$VLLM_PY; cfg=deepseek_r1_8b_nothink; out=$R/deepseek_r1_8b_nothink_judge.csv; extra=() ;;
    mathprm)  py=$PY;      cfg=mathprm_16bit;          out=$R/mathprm_16bit_judge.csv;          extra=(--set "output.steps=$R/mathprm_16bit_steps.csv") ;;
    *) echo "unknown judge $j"; continue ;;
  esac
  [ -n "$SMOKE" ] && extra+=(--set "data.limit=$SMOKE" --set "output.solutions=$out")
  echo "=== $j -> $out"
  "$py" -m src.run $E/configs/$cfg.yaml "${extra[@]}" 2>&1 | tee "${out%.csv}.log" || echo "!!! $j failed (see ${out%.csv}.log)"
done
