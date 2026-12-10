# Fixed V4 single-LoRA image config (sourced by /code/predict.sh and /code/predict_notebook.ipynb).
LIFEMATE_SUBMISSION_CONFIG=${LIFEMATE_SUBMISSION_CONFIG:-v4}
if [ "$LIFEMATE_SUBMISSION_CONFIG" != "v4" ]; then
  echo "unsupported LIFEMATE_SUBMISSION_CONFIG: $LIFEMATE_SUBMISSION_CONFIG (expected v4)" >&2
  exit 2
fi
source /code/configs/final_v4.sh || { echo "missing /code/configs/final_v4.sh" >&2; exit 1; }
case "${LIFEMATE_SCHEMA_GUIDANCE:-}" in
  0|1) ;;
  *) echo "invalid LIFEMATE_SCHEMA_GUIDANCE for v4: ${LIFEMATE_SCHEMA_GUIDANCE:-<unset>}; expected 0 or 1" >&2; exit 1 ;;
esac
export LIFEMATE_SCHEMA_GUIDANCE
LLM_DIR=/code/models/llm_base
MODELS=/code/models
export LIFEMATE_SERVED_MODEL=$LORA_NAME
export LIFEMATE_ASR_DIR=$MODELS/$ASR_DIRNAME
export LIFEMATE_ASR_THREADS=8
export LIFEMATE_DEADLINE=27                      # seconds per sample, ASR included (limit 30)
export LIFEMATE_ORCHESTRATION=$AGENT_ORCHESTRATION
export LIFEMATE_RETRY_CAP=$AGENT_RETRY_CAP
export LIFEMATE_BRANCH_A=$AGENT_BRANCH_A
export LIFEMATE_MAX_TURNS=$AGENT_MAX_TURNS
export LIFEMATE_ENSEMBLE=$ENSEMBLE
export LIFEMATE_ENSEMBLE_VOTE_MODE=$ENSEMBLE_VOTE_MODE
export LIFEMATE_ENSEMBLE_ADAPTIVE4=$ENSEMBLE_ADAPTIVE4
export LIFEMATE_AGENT_MEMORY=$AGENT_MEMORY
export LIFEMATE_MEMORY_BANK=$MEMORY_BANK_PATH
export LIFEMATE_MEMORY_BANK_SHA256=$MEMORY_BANK_SHA256
LORA_MODULES=()
for pair in "${LORA_ADAPTERS[@]}"; do LORA_MODULES+=("${pair%%=*}=$MODELS/${pair#*=}"); done
VLLM_FLAGS=("${VLLM_MODEL_FLAGS[@]}" "${VLLM_LORA_FLAGS[@]}" --gpu-memory-utilization 0.85 --max-num-seqs 4)

# The vLLM server of predict.sh and predict_notebook.ipynb: loopback only (the container has no network), base model + single V4 LoRA.
vllm_server() {
  exec python3 -m vllm.entrypoints.openai.api_server --model "$LLM_DIR" --served-model-name base --host 127.0.0.1 --port 8000 \
    --lora-modules "${LORA_MODULES[@]}" "${VLLM_FLAGS[@]}"
}
