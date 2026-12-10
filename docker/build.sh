#!/usr/bin/env bash
# Build, offline-test (--network none), and atomically export the Final V4 single-LoRA submission image.
# Usage:
#   TEAM=ZALAI bash docker/build.sh build     # builds zac2026_lifemate_zalai:v1 from staged V4 dir
#   TEAM=ZALAI bash docker/build.sh test      # runs --network none on data/train+public_test/public_test
#   TEAM=ZALAI bash docker/build.sh export    # writes zac2026_ZALAI.tar.gz + .md5 + .sha256
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/final_v4.sh

TEAM=${TEAM:-ZALAI}
TAG=${TAG:-v1}
IMAGE=zac2026_lifemate_${TEAM,,}:$TAG
V4_STAGE=${V4_STAGE:-outputs/final_v4/zalai_v4_sg1_stage}
DOCKER=${DOCKER:-docker}

resolve_guidance() {
  local default_sg=$1 sg
  if [ "${SCHEMA_GUIDANCE+set}" = set ] && [ "${LIFEMATE_SCHEMA_GUIDANCE+set}" = set ] && [ "$SCHEMA_GUIDANCE" != "$LIFEMATE_SCHEMA_GUIDANCE" ]; then
    echo "conflicting SCHEMA_GUIDANCE=$SCHEMA_GUIDANCE and LIFEMATE_SCHEMA_GUIDANCE=$LIFEMATE_SCHEMA_GUIDANCE" >&2
    exit 2
  fi
  if [ "${SCHEMA_GUIDANCE+set}" = set ]; then
    sg=$SCHEMA_GUIDANCE
  elif [ "${LIFEMATE_SCHEMA_GUIDANCE+set}" = set ]; then
    sg=$LIFEMATE_SCHEMA_GUIDANCE
  else
    sg=$default_sg
  fi
  case "$sg" in
    0|1) printf '%s' "$sg" ;;
    *) echo "invalid SCHEMA_GUIDANCE='$sg'; expected 0 or 1" >&2; exit 2 ;;
  esac
}

run_offline_test() {
  local img=$1 split=$2 out_dir=$3
  [ -d "$split" ] || { echo "missing split dir $split" >&2; exit 1; }
  if [ -e "$out_dir" ] && [ -n "$(ls -A "$out_dir" 2>/dev/null)" ]; then
    echo "refusing to overwrite non-empty output $out_dir; choose a new OUT_DIR or TAG" >&2
    exit 1
  fi
  local docker_env=()
  if [ -n "${LIFEMATE_LIMIT:-}" ]; then
    [[ "$LIFEMATE_LIMIT" =~ ^[1-9][0-9]*$ ]] || { echo "LIFEMATE_LIMIT must be a positive integer" >&2; exit 2; }
    docker_env+=(-e "LIFEMATE_LIMIT=$LIFEMATE_LIMIT")
  fi
  mkdir -p "$out_dir"
  $DOCKER run --rm --gpus '"device=0"' --network none "${docker_env[@]}" \
    -v "$(realpath "$split")":/data/$(basename "$split"):ro \
    -v "$(realpath "$out_dir")":/result "$img" bash /code/predict.sh
}

export_atomic_archive() {
  local img=$1 archive=$2
  if [ -e "$archive" ] || [ -e "${archive}.md5" ] || [ -e "${archive}.sha256" ]; then
    echo "refusing to overwrite existing archive $archive (or checksum file); choose a new TAG or ARCHIVE" >&2
    exit 1
  fi
  local tmp_archive="${archive}.tmp.$$"
  trap 'rm -f "$tmp_archive"' EXIT
  $DOCKER save "$img" | gzip > "$tmp_archive"
  mv "$tmp_archive" "$archive"
  trap - EXIT
  md5sum "$archive" | tee "${archive}.md5"
  sha256sum "$archive" | tee "${archive}.sha256"
}

case "${1:-}" in
  build)
    sg=$(resolve_guidance 1)
    for f in "$V4_STAGE/llm_base/config.json" "$V4_STAGE/models/$ASR_DIRNAME/tokens.txt" \
             "$V4_STAGE/models/$LORA_DIRNAME/adapter_config.json" "$V4_STAGE/models/$LORA_DIRNAME/adapter_model.safetensors" \
             configs/final_v4.sh src/lifemate/schema_guidance.py src/lifemate/agent.py src/lifemate/docker_predict.py; do
      [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }
    done
    bad_file=$(find "$V4_STAGE/models" "$V4_STAGE/llm_base" \( -name '.cache' -o -name 'optimizer.pt' -o -name 'scheduler.pt' -o -name 'checkpoint-*' \) -print -quit 2>/dev/null || true)
    if [ -n "$bad_file" ]; then
      echo "forbidden artifact in staging dir: $bad_file" >&2
      exit 1
    fi
    for d in "$V4_STAGE/models"/*; do
      name=$(basename "$d")
      if [ "$name" != "$ASR_DIRNAME" ] && [ "$name" != "$LORA_DIRNAME" ]; then
        echo "unexpected folder in staged models: $d" >&2
        exit 1
      fi
    done
    if $DOCKER image inspect "$IMAGE" >/dev/null 2>&1; then
      echo "refusing to overwrite existing image $IMAGE; choose a new TAG or untag old alias" >&2
      exit 1
    fi
    tar -ch --exclude=__pycache__ --exclude='*.pyc' .dockerignore configs docker scripts src pyproject.toml README.md \
        "$V4_STAGE/llm_base" "$V4_STAGE/models" \
      | $DOCKER build --platform linux/amd64 -f docker/Dockerfile \
          --build-arg BASE_MODEL="$V4_STAGE/llm_base" \
          --build-arg RELEASE="$V4_STAGE/models" \
          --build-arg "LIFEMATE_SCHEMA_GUIDANCE=$sg" \
          -t "$IMAGE" -
    ;;
  test)
    split=${DATA:-$PWD/data/train+public_test/public_test}
    out_dir=${OUT_DIR:-$PWD/result_docker_${TAG}}
    run_offline_test "$IMAGE" "$split" "$out_dir"
    ;;
  export)
    archive=${ARCHIVE:-zac2026_${TEAM}.tar.gz}
    export_atomic_archive "$IMAGE" "$archive"
    ;;
  *)
    echo "usage: TEAM=<team> bash docker/build.sh build|test|export" >&2
    exit 2
    ;;
esac
