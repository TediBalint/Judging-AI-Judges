#!/usr/bin/env bash
# Runs the whole experiment. Call it with a path, e.g. from the project root:
#   ./experiments/exp_010_mixed_solutions/run.sh                 # all conditions (0.5, 0.8, 1.0, 1.0 without final steps, 1.5)
#   F="f100" ./experiments/exp_010_mixed_solutions/run.sh        # only some
# Extra args are passed to every judge run, e.g. --set data.limit=5 --set output.solutions=...
# Judging uses vLLM, so everything runs in the `vllm` env (override with VLLM_PYTHON=...).
# The baseline (the original solutions) is NOT judged here: it's exp_007's selene_baseline.csv (same answer-stripped
# texts, same Selene setup).
set -euo pipefail
cd "$(dirname "$0")/../.."
VLLM_PYTHON="${VLLM_PYTHON:-/home/research/miniconda3/envs/vllm/bin/python}"
"$VLLM_PYTHON" -c "import vllm" 2>/dev/null || { echo "vllm is not installed in $VLLM_PYTHON (see experiments/exp_006_selene_backends/README.md, Setup)." >&2; exit 1; }
EXP=experiments/exp_010_mixed_solutions/configs
for f in ${F:-f050 f080 f100 f100_nolast f150}; do
  "$VLLM_PYTHON" -m src.run $EXP/build_inputs_$f.yaml
  "$VLLM_PYTHON" -m src.run $EXP/selene_mixed_$f.yaml "$@"
done
