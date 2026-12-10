#!/usr/bin/env bash
# Entry point of the image: bash /code/predict.sh (no arguments). Reads /data/<split>, writes /result/submission.jsonl
# (one line per sample: id, tool_calls, state_hash, time in ms) and /result/logs/ (trace of every sample, vLLM log).
# 1. start a local vLLM server (loopback only; the container has no network) with the base model and the LoRA adapter(s)
# 2. run the samples one by one: Gipformer ASR on CPU, then the agent loop on that sample's single ToolEnv
set -uo pipefail
cd /code
source ./flags.sh
mkdir -p /result/logs
t0=$(date +%s)
vllm_server > /result/logs/vllm.log 2>&1 &
server=$!
until curl -fsS http://127.0.0.1:8000/v1/models > /dev/null 2>&1; do
  kill -0 $server 2>/dev/null || { echo "vLLM failed to start, see /result/logs/vllm.log"; tail -20 /result/logs/vllm.log; exit 1; }
  sleep 5
done
echo "lifemate: model loaded in $(( $(date +%s) - t0 ))s"
predict_args=()
if [[ -n "${LIFEMATE_LIMIT:-}" ]]; then
  [[ "$LIFEMATE_LIMIT" =~ ^[1-9][0-9]*$ ]] || { echo "LIFEMATE_LIMIT must be a positive integer" >&2; exit 2; }
  predict_args+=(--limit "$LIFEMATE_LIMIT")
fi
python3 -m lifemate.docker_predict --data /data --out /result "${predict_args[@]}"
status=$?
kill $server; wait $server 2>/dev/null
echo "lifemate: done in $(( $(date +%s) - t0 ))s (exit $status)"
exit $status
