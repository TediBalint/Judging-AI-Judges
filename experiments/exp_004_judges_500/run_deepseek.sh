#!/usr/bin/env bash
# DeepSeek-R1-0528-Qwen3-8B judge on the 1500 solutions of the 500 questions, without and with reasoning (vLLM).
# Run from the project root:
#   bash experiments/exp_004_judges_500/run_deepseek.sh [nothink|think ...]   (default: both, nothink first)
#   SMOKE=5 bash experiments/exp_004_judges_500/run_deepseek.sh                (test: first 5 solutions -> outputs/smoke/)
# ⚠ A judge run overwrites its result CSV (no resume).
set -uo pipefail
E=experiments/exp_004_judges_500
VLLM_PY=/home/research/miniconda3/envs/vllm/bin/python
SMOKE=${SMOKE:-}
modes=("$@"); [ ${#modes[@]} -gt 0 ] || modes=(nothink think)
for mode in "${modes[@]}"; do
  cfg=$E/configs/deepseek_r1_8b_$mode.yaml
  if [ -n "$SMOKE" ]; then
    out=outputs/smoke/deepseek_r1_8b_${mode}_judge.csv
    extra=(--set "data.limit=$SMOKE" --set "output.solutions=$out")
  else
    out=$E/results/deepseek_r1_8b_${mode}_judge.csv
    extra=()
  fi
  mkdir -p "$(dirname "$out")"
  echo "=== $mode -> $out"
  "$VLLM_PY" -m src.run "$cfg" "${extra[@]}" 2>&1 | tee "${out%.csv}.log" || echo "!!! $mode failed (see ${out%.csv}.log)"
done
