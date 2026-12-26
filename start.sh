#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
export PORT="${PORT:-8031}"
BIND_ADDRESS="$(inkling_bind_address)"
export BIND_ADDRESS
# Compare effective launch settings on a repeated start without logging local paths.
INKLING_LAUNCH_SETTINGS="$(printf '%s\0' "$MODEL_REVISION" "$MODEL_DIR" "$BASE_IMAGE" "$IMAGE" "$CACHE_VOLUME" \
  "$GPU" "${GPU_UTIL:-}" "$MAX_MODEL_LEN" "$MAX_NUM_SEQS" "$MAX_NUM_BATCHED_TOKENS" "$KV_CACHE_DTYPE" \
  "$DSPARK_TOKENS" "$SERVED_MODEL_ID" "$BIND_ADDRESS" | sha256sum)"
export INKLING_LAUNCH_SETTINGS
exec python3 "$SCRIPT_DIR/lifecycle.py" start "$SCRIPT_DIR" "$PORT" "$SERVED_MODEL_ID"
