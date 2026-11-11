#!/usr/bin/env bash
# Runs all conditions. Call with a path, e.g. ./experiments/exp_006_selene_backends/run.sh
# HF runs use the research env, vLLM runs the separate `vllm` env (vLLM pins its own torch).
# Override with HF_PYTHON=... / VLLM_PYTHON=...; extra args go to every run (e.g. --set data.limit=20).
set -euo pipefail
cd "$(dirname "$0")/../.."
HF_PYTHON="${HF_PYTHON:-/home/research/miniconda3/envs/research/bin/python}"
VLLM_PYTHON="${VLLM_PYTHON:-/home/research/miniconda3/envs/vllm/bin/python}"
for py in "$HF_PYTHON" "$VLLM_PYTHON"; do
  if [ ! -x "$py" ]; then
    echo "Python not found: $py" >&2
    echo "Create the env first, see experiments/exp_006_selene_backends/README.md (Setup)." >&2
    exit 1
  fi
done
"$VLLM_PYTHON" -c "import vllm" 2>/dev/null || { echo "vllm is not installed in $VLLM_PYTHON (see README, Setup)." >&2; exit 1; }
EXP=experiments/exp_006_selene_backends/configs
for cond in vllm_fp8 vllm_fp8_seed1; do "$VLLM_PYTHON" -m src.run $EXP/$cond.yaml "$@"; done
for cond in hf_bnb4_single_bos hf_bnb4; do "$HF_PYTHON" -m src.run $EXP/$cond.yaml "$@"; done
