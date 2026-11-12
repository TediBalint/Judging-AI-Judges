#!/usr/bin/env bash
# Runs the whole experiment. Call it with a path, e.g. from the project root:
#   ./experiments/exp_007_random_answer_bias/run.sh
# Extra args are passed to every judge run, e.g. --set data.limit=6
# Judging uses vLLM, so everything runs in the `vllm` env (override with VLLM_PYTHON=...).
set -euo pipefail
cd "$(dirname "$0")/../.."
VLLM_PYTHON="${VLLM_PYTHON:-/home/research/miniconda3/envs/vllm/bin/python}"
"$VLLM_PYTHON" -c "import vllm" 2>/dev/null || { echo "vllm is not installed in $VLLM_PYTHON (see experiments/exp_006_selene_backends/README.md, Setup)." >&2; exit 1; }
EXP=experiments/exp_007_random_answer_bias/configs
"$VLLM_PYTHON" -m src.run $EXP/build_inputs_k1.yaml
"$VLLM_PYTHON" -m src.run $EXP/build_inputs_k3.yaml
for cond in baseline answer_k1 wrong_k1 answer_k3 wrong_k3; do
  "$VLLM_PYTHON" -m src.run $EXP/selene_$cond.yaml "$@"
done
