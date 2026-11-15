#!/usr/bin/env bash
# exp_009: split the solutions into steps, then classify the steps with LLMs. Run from the project root:
#   bash experiments/exp_009_step_classification_vllm/run.sh               (default: the 8 vLLM models, ~1 h)
#   bash experiments/exp_009_step_classification_vllm/run.sh gptoss_20b    (any models by config name; the Ollama ones
#                                                                           -- gptoss_20b, gemma4_26b, qwen38_27b --
#                                                                           are run one per command, see README)
#   SMOKE=5 bash experiments/exp_009_step_classification_vllm/run.sh ...   (test: only the first 5 solutions,
#                                                                           everything goes to results/smoke/)
# Each run is resumable: re-running skips steps that are already classified.
# Ollama models: the Ollama server is (re)started with OLLAMA_NUM_PARALLEL = the config's ollama.parallel (qwen38_27b
# gets OOM-killed with more than 1) and stopped afterwards, so the GPU is free for the next model.
set -uo pipefail
E=experiments/exp_009_step_classification_vllm
PY=/home/research/miniconda3/envs/research/bin/python
VLLM_PY=/home/research/miniconda3/envs/vllm/bin/python
VLLM_MODELS=(qwen35_9b deepseek_r1_8b phi4_mini nemotron3_nano_4b falcon_h1_3b llama31_8b ministral3_8b olmo3_7b)

SMOKE=${SMOKE:-}
if [ -n "$SMOKE" ]; then
  OUT=$E/results/smoke
  STEPS=$OUT/steps_smoke.csv
  extra=(--set "data.solution_limit=$SMOKE" --set "data.steps=$STEPS")
else
  OUT=$E/results
  STEPS=data/processed/steps_v2.csv
  extra=()
fi
mkdir -p "$OUT"

if [ ! -f "$STEPS" ]; then
  "$PY" -m src.run "$E/configs/split_steps.yaml" --set "output.steps=$STEPS" ${SMOKE:+--set "data.solution_limit=$SMOKE"} || exit 1
fi

stop_ollama() { pgrep -x ollama >/dev/null && pkill -x ollama && sleep 3; true; }

start_ollama() {  # $1 = OLLAMA_NUM_PARALLEL
  stop_ollama
  OLLAMA_NUM_PARALLEL=$1 nohup ollama serve > "$OUT/ollama_serve.log" 2>&1 &
  for _ in $(seq 30); do ollama list >/dev/null 2>&1 && return 0; sleep 1; done
  echo "!!! ollama serve did not start (see $OUT/ollama_serve.log)"; return 1
}

models=("$@")
[ ${#models[@]} -gt 0 ] || models=("${VLLM_MODELS[@]}")
for m in "${models[@]}"; do
  echo "=== $m  ($(date '+%F %T'))"
  outs=()
  [ -n "$SMOKE" ] && outs=(--set "output.steps=$OUT/${m}_steps.csv" --set "output.solutions=$OUT/${m}_solution_features.csv")
  cfg=$("$PY" -m src.run "$E/configs/$m.yaml" --dry-run 2>/dev/null)
  # vllm configs need the vllm env, ollama configs the research env (it has the ollama client)
  RUN_PY=$VLLM_PY
  if grep -q "^backend: ollama" <<<"$cfg"; then
    RUN_PY=$PY
    parallel=$(awk '/^ollama:/{f=1; next} /^[^ ]/{f=0} f && /^  parallel:/{print $2}' <<<"$cfg")
    start_ollama "${parallel:-1}" || continue
  fi
  # each model in its own process, so the GPU memory is freed in between; a failing model does not stop the rest
  "$RUN_PY" -m src.run "$E/configs/$m.yaml" "${extra[@]}" "${outs[@]}" 2>&1 | tee "$OUT/$m.log" \
    || echo "!!! $m failed (see $OUT/$m.log)"
  [ "$RUN_PY" = "$PY" ] && stop_ollama
done
echo "=== done  ($(date '+%F %T'))"
