#!/usr/bin/env bash
# Runs the whole experiment. Call it with a path, e.g. from the project root:
#   ./experiments/exp_008_step_removal/run.sh            # all k = 1..5
#   K="1 3" ./experiments/exp_008_step_removal/run.sh    # only some k
# Extra args are passed to every judge run, e.g. --set data.limit=6
# Judging uses vLLM, so everything runs in the `vllm` env (override with VLLM_PYTHON=...).
# The baseline is NOT judged here: it's exp_007's selene_baseline.csv (same answer-stripped texts, same setup).
set -euo pipefail
cd "$(dirname "$0")/../.."
VLLM_PYTHON="${VLLM_PYTHON:-/home/research/miniconda3/envs/vllm/bin/python}"
"$VLLM_PYTHON" -c "import vllm" 2>/dev/null || { echo "vllm is not installed in $VLLM_PYTHON (see experiments/exp_006_selene_backends/README.md, Setup)." >&2; exit 1; }
EXP=experiments/exp_008_step_removal/configs
for k in ${K:-1 2 3 4 5}; do
  "$VLLM_PYTHON" -m src.run $EXP/build_inputs_k$k.yaml
  "$VLLM_PYTHON" -m src.run $EXP/selene_removed_k$k.yaml "$@"
done
