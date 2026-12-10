#!/usr/bin/env bash
# Run lifemate.docker_predict outside Docker with the Final V4 single-LoRA settings against scripts/infer/serve.sh.
#   bash scripts/infer/serve.sh                                   # terminal 1
#   bash scripts/infer/docker_local.sh public_test outputs/docker_local [--limit 20]
set -euo pipefail
cd "$(dirname "$0")/../.."
source configs/final_v4.sh
if [ -n "${CONFIG_FILE:-}" ] && [ "$CONFIG_FILE" != "configs/final_v4.sh" ]; then
  [ -f "$CONFIG_FILE" ] || { echo "missing CONFIG_FILE $CONFIG_FILE" >&2; exit 1; }
  source "$CONFIG_FILE"
fi
split=$1; out=$2; shift 2
release=${RELEASE_DIR:-outputs/final_v4/docker_release}
stage=$(mktemp -d)
ln -s "$PWD/data/train+public_test/$split" "$stage/$split"
export LIFEMATE_SERVED_MODEL=$LORA_NAME LIFEMATE_ASR_DIR=$release/$ASR_DIRNAME LIFEMATE_ASR_THREADS=8 \
       LIFEMATE_DEADLINE=27 LIFEMATE_ORCHESTRATION=$AGENT_ORCHESTRATION LIFEMATE_RETRY_CAP=$AGENT_RETRY_CAP LIFEMATE_BRANCH_A=${AGENT_BRANCH_A:-0} \
       LIFEMATE_MAX_TURNS=$AGENT_MAX_TURNS LIFEMATE_ENSEMBLE=$ENSEMBLE \
       LIFEMATE_ENSEMBLE_VOTE_MODE=${ENSEMBLE_VOTE_MODE:-exact} LIFEMATE_ENSEMBLE_ADAPTIVE4=${ENSEMBLE_ADAPTIVE4:-0} \
       LIFEMATE_AGENT_MEMORY=${AGENT_MEMORY:-0} LIFEMATE_MEMORY_BANK=${MEMORY_BANK_PATH:-} \
       LIFEMATE_MEMORY_BANK_SHA256=${MEMORY_BANK_SHA256:-} LIFEMATE_SCHEMA_GUIDANCE=${LIFEMATE_SCHEMA_GUIDANCE:-1}
PYTHONPATH=src .venv/bin/python -m lifemate.docker_predict --data "$stage" --out "$out" "$@"
rm -rf "$stage"
