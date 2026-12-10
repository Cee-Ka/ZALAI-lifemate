#!/usr/bin/env bash
# Local vLLM server (127.0.0.1:8000) for Qwen3.5-4B with the Final V4 single-LoRA settings.
#   bash scripts/infer/serve.sh                      # base model + sft_v4_final LoRA
#   bash scripts/infer/serve.sh name=adapter_dir ... # base model + custom adapters
#   bash scripts/infer/serve.sh none                 # base model only (served as "qwen35_base")
set -euo pipefail
cd "$(dirname "$0")/../.."
source configs/final_v4.sh
if [ -n "${CONFIG_FILE:-}" ] && [ "$CONFIG_FILE" != "configs/final_v4.sh" ]; then
  [ -f "$CONFIG_FILE" ] || { echo "missing CONFIG_FILE $CONFIG_FILE" >&2; exit 1; }
  source "$CONFIG_FILE"
fi
export LIFEMATE_SCHEMA_GUIDANCE=${LIFEMATE_SCHEMA_GUIDANCE:-1}
base=$(realpath models/qwen3.5-4b)
[ -f "$base/config.json" ] || { echo "missing $base; run scripts/setup/get_models.sh" >&2; exit 1; }
if [ $# -eq 0 ]; then
  release=${RELEASE_DIR:-outputs/final_v4/docker_release}
  for pair in "${LORA_ADAPTERS[@]}"; do
    dir=$release/${pair#*=}
    [ -f "$dir/adapter_config.json" ] || { echo "missing $dir; restore or stage weights first" >&2; exit 1; }
    set -- "$@" "${pair%%=*}=$(realpath "$dir")"
  done
fi
lora=()
if [ "$1" != none ]; then lora=(--enable-lora --max-lora-rank 32 --max-loras $# --lora-modules "$@"); fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
exec .venv/bin/vllm serve "$base" --served-model-name qwen35_base "$base" --host 127.0.0.1 --port "${PORT:-8000}" \
  "${VLLM_MODEL_FLAGS[@]}" --gpu-memory-utilization "${GPU_MEM:-0.66}" ${NO_PREFIX_CACHE:+--no-enable-prefix-caching} "${lora[@]}"
