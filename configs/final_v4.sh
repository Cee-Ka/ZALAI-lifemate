# Final V4 full-TRAIN + schema-guidance submission override (reuses pinned base Qwen, E1P, and release ASR).
# Source after configs/release.sh (as docker/flags.sh, docker/build.sh, and scripts/infer/*.sh do).
RELEASE_NAME=final_v4_docker
RELEASE_DIR=outputs/final_v4/docker_release
ASR_DIRNAME=asr-gipformer
LORA_NAME=sft_v4_final
LORA_DIRNAME=llm-lora-v4
ENSEMBLE=""
LORA_ADAPTERS=("$LORA_NAME=$LORA_DIRNAME")
VLLM_MODEL_FLAGS=(--language-model-only --dtype bfloat16 --max-model-len 16384 --seed 42
                  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3)
VLLM_LORA_FLAGS=(--enable-lora --max-lora-rank 32 --max-loras "${#LORA_ADAPTERS[@]}")
export LIFEMATE_MERGE_SYSTEM=1
export LIFEMATE_LLM_EXTRA='{"chat_template_kwargs": {"enable_thinking": false}}'
if [ "${LIFEMATE_SCHEMA_GUIDANCE+set}" != set ]; then
  export LIFEMATE_SCHEMA_GUIDANCE=1
fi
AGENT_ORCHESTRATION=E1P
AGENT_RETRY_CAP=2
AGENT_BRANCH_A=0
AGENT_MAX_TURNS=10
AGENT_MEMORY=0
MEMORY_BANK_PATH=
MEMORY_BANK_SHA256=
ENSEMBLE_VOTE_MODE=exact
ENSEMBLE_ADAPTIVE4=0
AGENT_FLAGS=(--orchestration "$AGENT_ORCHESTRATION" --asr-lowercase --dedup-calls --retry-cap "$AGENT_RETRY_CAP"
             --max-turns "$AGENT_MAX_TURNS")
