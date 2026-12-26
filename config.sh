#!/usr/bin/env bash
MODEL_REPO="thinkingmachines/Inkling-2-Mini"
MODEL_REVISION="ed40e7da625f594fc9c4990f5f66be24873c22d7"
MODEL_ID="inkling-2-mini"
# Docker treats a bare relative path as a named volume.
MODEL_DIR="$(realpath -m -- "${MODEL_DIR:-$HOME/models/$MODEL_REPO}")"
# Larger chunks are faster on long inputs but failed cached tool replay.
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-1024}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
DSPARK_TOKENS="${DSPARK_TOKENS:-7}"
GPU="${GPU_UUID:-${GPU:-0}}"
SERVED_MODEL_ID="${SERVED_MODEL_ID-$MODEL_ID}"
BASE_IMAGE="vllm/vllm-openai@sha256:5b98bd1ff3a05d6769438a24fdf2b700a6a97fd34a2981379d49f8b28c65e903"
GROUPED_IMAGE="inkling-2-mini-rtx5090:fc6955592-cta192-6abd1175"
GROUPED_CACHE="inkling-2-mini-fc6955592-cta192"
IMAGE_PATCH=""
PLANNER_SHA256=""
case "${INKLING_RUNTIME:-v3}" in
  v2|native)
    INKLING_RUNTIME=v2
    if [[ "${IMAGE:-$BASE_IMAGE}" != "$BASE_IMAGE" ]]; then
      echo "[inkling] Unset IMAGE for the pinned native runtime" >&2
      exit 1
    fi
    IMAGE="$BASE_IMAGE"
    CACHE_VOLUME="${CACHE_VOLUME:-inkling-2-mini-fc6955592}"
    ;;
  v3|v2-grouped)
    INKLING_RUNTIME=v3
    if [[ "${IMAGE:-$GROUPED_IMAGE}" != "$GROUPED_IMAGE" ]]; then
      echo "[inkling] Unset IMAGE for the grouped runtime" >&2
      exit 1
    fi
    IMAGE="$GROUPED_IMAGE"
    IMAGE_PATCH="patch_grouped.py"
    PLANNER_SHA256="6abd1175bd1c0ccb3b235b1e111d39cc1b5ac596316c97822ced9868a3470758"
    CACHE_VOLUME="${CACHE_VOLUME:-$GROUPED_CACHE}"
    ;;
  v1|november)
    INKLING_RUNTIME=v1
    BASE_IMAGE="vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
    IMAGE="${IMAGE:-inkling-2-mini-rtx5090:c2dc759f}"
    IMAGE_PATCH="patch_sm120.py"
    if [[ "$IMAGE" == "$GROUPED_IMAGE" ]]; then
      echo "[inkling] IMAGE is reserved for v3" >&2
      exit 1
    fi
    CACHE_VOLUME="${CACHE_VOLUME:-inkling-2-mini-cache}"
    ;;
  *) echo "[inkling] INKLING_RUNTIME must be v1, v2 or v3" >&2; exit 1 ;;
esac
case "$INKLING_RUNTIME:$CACHE_VOLUME" in
  v3:inkling-2-mini-fc6955592|v3:inkling-2-mini-cache|v1:"$GROUPED_CACHE"|v2:"$GROUPED_CACHE")
    echo "[inkling] Unset CACHE_VOLUME to keep compiler caches separate" >&2
    exit 1 ;;
esac

inkling_bind_address() {
  python3 -I - "${BIND_ADDRESS:-127.0.0.1}" <<'PY'
import ipaddress
import sys

host = sys.argv[1]
bracketed = host.startswith("[") and host.endswith("]")
try:
    address = ipaddress.ip_address(host[1:-1] if bracketed else host)
except ValueError:
    sys.exit("[inkling] BIND_ADDRESS must be an IPv4 or IPv6 literal")
if "%" in host or (bracketed and address.version != 6):
    sys.exit("[inkling] BIND_ADDRESS must be an IPv4 or IPv6 literal (brackets only for IPv6)")
print(f"[{address}]" if address.version == 6 else address)
PY
}
