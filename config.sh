#!/usr/bin/env bash
MODEL_REPO="thinkingmachines/Inkling-2-Mini"
MODEL_REVISION="ed40e7da625f594fc9c4990f5f66be24873c22d7"
MODEL_ID="inkling-2-mini"
MODEL_DIR="${MODEL_DIR:-$HOME/models/$MODEL_REPO}"
# Larger chunks are faster on long inputs but failed cached tool replay.
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-1024}"
case "${INKLING_RUNTIME:-v2}" in
  v2|native)
    INKLING_RUNTIME=v2
    BASE_IMAGE="vllm/vllm-openai@sha256:5b98bd1ff3a05d6769438a24fdf2b700a6a97fd34a2981379d49f8b28c65e903"
    if [[ "${IMAGE:-$BASE_IMAGE}" != "$BASE_IMAGE" ]]; then
      echo "[inkling] Unset IMAGE for the pinned native runtime" >&2
      exit 1
    fi
    IMAGE="$BASE_IMAGE"
    CACHE_VOLUME="${CACHE_VOLUME:-inkling-2-mini-fc6955592}"
    ;;
  v1|november)
    INKLING_RUNTIME=v1
    BASE_IMAGE="vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
    IMAGE="${IMAGE:-inkling-2-mini-rtx5090:c2dc759f}"
    CACHE_VOLUME="${CACHE_VOLUME:-inkling-2-mini-cache}"
    ;;
  *) echo "[inkling] INKLING_RUNTIME must be v1 or v2" >&2; exit 1 ;;
esac
