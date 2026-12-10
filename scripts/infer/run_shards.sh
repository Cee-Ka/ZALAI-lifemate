#!/usr/bin/env bash
# Run the V4 agent on a split in N parallel shards against the local vLLM server (scripts/infer/serve.sh).
#   bash scripts/infer/run_shards.sh <prefix> <ids.json|all> <shards> <source: asr|oracle> <model: sft|base> [orchestration] [port]
set -euo pipefail
cd "$(dirname "$0")/../.."
source configs/final_v4.sh
if [ -n "${CONFIG_FILE:-}" ] && [ "$CONFIG_FILE" != "configs/final_v4.sh" ]; then
  [ -f "$CONFIG_FILE" ] || { echo "missing CONFIG_FILE $CONFIG_FILE" >&2; exit 1; }
  source "$CONFIG_FILE"
fi
export LIFEMATE_SCHEMA_GUIDANCE=${LIFEMATE_SCHEMA_GUIDANCE:-1}
prefix=$1; ids=$2; shards=$3; source=$4; model=$5; orch=${6:-}; port=${7:-8000}
split=${SPLIT:-train}
release=${RELEASE_DIR:-outputs/final_v4/docker_release}
asr_dir=${ASR_DIR:-$release/$ASR_DIRNAME}
suffix=val; [ "$split" = public_test ] && suffix=public
cache=${CACHE:-outputs/asr/$(basename "$asr_dir")_$suffix/asr_outputs.jsonl}
mkdir -p outputs/splits/shards outputs/logs
.venv/bin/python - "$ids" "$shards" "$prefix" "data/train+public_test/$split/$split.jsonl" <<'PY'
import json, sys
src, n, prefix, split_file = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
ids = [json.loads(l)["id"] for l in open(split_file, encoding="utf-8") if l.strip()] if src == "all" else json.load(open(src))
for k in range(n):
    json.dump(ids[k::n], open(f"outputs/splits/shards/{prefix}_s{k}.json", "w"))
PY
args=(--split "$split" --allow-failures --deadline "${DEADLINE:-900}" --llm-url "http://127.0.0.1:${port}/v1/chat/completions" "${AGENT_FLAGS[@]}")
[ -n "$orch" ] && args+=(--orchestration "$orch")
if [ "$source" = asr ]; then
  [ -f "$cache" ] || { echo "missing ASR cache $cache (scripts/infer/asr_cache.py) or set CACHE" >&2; exit 1; }
  args+=(--transcript-source cached-asr --transcripts-jsonl "$cache" --asr-dir "$asr_dir")
else args+=(--transcript-source train-reference); fi
if [ "$model" = sft ]; then args+=(--adapter-dir "${ADAPTER:-$release/$LORA_DIRNAME}" --llm-served-model "${SERVED:-$LORA_NAME}"); fi
if [ -n "${EXTRA:-}" ]; then read -r -a extra <<< "$EXTRA"; args+=("${extra[@]}"); fi
pids=()
for ((k = 0; k < shards; k++)); do
  PYTHONPATH=src .venv/bin/python -m lifemate.cli evaluate "${args[@]}" --sample-ids "outputs/splits/shards/${prefix}_s${k}.json" \
    --run-id "${prefix}_s${k}" > "outputs/logs/${prefix}_s${k}.log" 2>&1 &
  pids+=($!)
done
status=0
for k in "${!pids[@]}"; do wait "${pids[$k]}" || { status=1; echo "shard ${prefix}_s$k failed: outputs/logs/${prefix}_s$k.log" >&2; }; done
echo "$prefix done (status $status)"
exit $status
