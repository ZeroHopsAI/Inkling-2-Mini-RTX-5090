#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
PORT="${PORT:-8031}"
PUBLISH_ADDRESS="$(inkling_bind_address)"
MIN_FREE_MIB="${MIN_FREE_MIB:-30000}"
die() { echo "[inkling] $*" >&2; exit 1; }
docker_prep() { timeout --kill-after=2s 10s docker "$@"; }

[[ "$GPU" != *,* ]] || die "Serve on exactly one GPU"
[[ "$PORT" =~ ^[1-9][0-9]{0,4}$ && "$PORT" -le 65535 ]] || die "Invalid port"
[[ "$DSPARK_TOKENS" == 0 || "$DSPARK_TOKENS" == 7 ]] || die "DSPARK_TOKENS must be 0 or 7 for this checkpoint"
python3 -I - "$SERVED_MODEL_ID" "$MAX_MODEL_LEN" \
  "$MAX_NUM_SEQS" "$MAX_NUM_BATCHED_TOKENS" "${GPU_UTIL:-}" "$MIN_FREE_MIB" <<'PY'
import re
import sys

def fail(message):
    sys.exit(f"[inkling] {message}")

def positive_int(name, value, *, allow_suffix=False):
    # vLLM accepts decimal suffixes and uppercase binary suffixes on token budgets.
    amount = value.strip()
    suffix = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([kKmMgGtT])", amount) if allow_suffix else None
    try:
        if suffix:
            number, unit = suffix.groups()
            power = "kmgt".index(unit.lower()) + 1
            result = int(number) * 1024**power if unit.isupper() else int(float(number) * 1000**power)
        else:
            result = int(amount)
    except (ValueError, OverflowError):
        result = 0
    if result <= 0:
        fail(f"{name} must be a positive integer")
    return result

model, context, slots, batch, utilization, free_mib = sys.argv[1:]
if not model.strip():
    fail("SERVED_MODEL_ID must not be blank")
if context.strip().lower() not in ("-1", "auto"):
    positive_int("MAX_MODEL_LEN", context, allow_suffix=True)
slots = positive_int("MAX_NUM_SEQS", slots)
batch = positive_int("MAX_NUM_BATCHED_TOKENS", batch, allow_suffix=True)
if batch < slots:
    fail("MAX_NUM_BATCHED_TOKENS must be at least MAX_NUM_SEQS")
if utilization:
    try:
        fraction = float(utilization)
    except ValueError:
        fraction = 0
    if not 0 < fraction <= 1:
        fail("GPU_UTIL must be greater than 0 and at most 1")
if not re.fullmatch(r"[0-9]{1,5}", free_mib) or int(free_mib) > 32768:
    fail("MIN_FREE_MIB must be a whole number between 0 and 32768")
PY

[[ -f "$MODEL_DIR/.installed-revision" && "$(cat "$MODEL_DIR/.installed-revision")" == "$MODEL_REVISION" ]] \
  || die "Run $SCRIPT_DIR/install.sh first"
# Check both pinned files, even when starting without speculation. install.sh verifies hashes.
[[ -s "$MODEL_DIR/config.json" && -s "$MODEL_DIR/model.safetensors.index.json" && \
   "$(stat -Lc %s "$MODEL_DIR/model-00001-of-00001.safetensors" 2>/dev/null)" == 19526019168 && \
   "$(stat -Lc %s "$MODEL_DIR/mtp.safetensors" 2>/dev/null)" == 635801416 ]] \
  || die "Incomplete checkpoint; run $SCRIPT_DIR/install.sh"
IMAGE_INFO="$(docker_prep image inspect -f '{{.Id}} {{if .Config.Labels}}{{index .Config.Labels "inkling.base-image"}} {{index .Config.Labels "inkling.planner-sha256"}}{{end}}' "$IMAGE")" \
  || die "Cannot inspect image $IMAGE; check Docker or run $SCRIPT_DIR/install.sh"
read -r IMAGE_ID IMAGE_BASE IMAGE_PLANNER <<< "$IMAGE_INFO"
[[ "$IMAGE_ID" =~ ^sha256:[0-9a-f]{64}$ ]] || die "Invalid Docker image ID"
if [[ -n "$IMAGE_PATCH" ]]; then
  [[ "$IMAGE_BASE" == "$BASE_IMAGE" && ( -z "$PLANNER_SHA256" || "$IMAGE_PLANNER" == "$PLANNER_SHA256" ) ]] \
    || die "Image $IMAGE does not match the pinned build; run INKLING_RUNTIME=$INKLING_RUNTIME $SCRIPT_DIR/install.sh"
  # A local tag can be reassigned between inspection and launch.
  IMAGE="$IMAGE_ID"
fi
# Recover foreground orphans only; lifecycle.py owns token-labelled launches.
if [[ -z "${INKLING_LIFECYCLE_ID:-}" && -d "/proc/$$" ]]; then
  CANDIDATES="$(docker_prep ps -a --no-trunc --filter "label=inkling.port=$PORT" \
    --format '{{.ID}} {{.Names}} {{.Label "inkling.client-pid"}} {{if .Label "inkling.lifecycle-id"}}managed{{end}}')" \
    || die "Cannot list foreground containers for port $PORT"
  while read -r ID NAME CLIENT_PID MANAGED; do
    [[ -z "$MANAGED" && "$ID" =~ ^[0-9a-f]{64}$ && "$CLIENT_PID" =~ ^[1-9][0-9]{0,9}$ &&
       "$CLIENT_PID" -le 2147483647 && "$NAME" == "inkling-2-mini-$PORT-$CLIENT_PID" ]] || continue
    # Keep any PID still present, even when its command line cannot be read.
    [[ -d "/proc/$CLIENT_PID" ]] || docker_prep rm -f "$ID" >/dev/null \
      || die "Cannot remove foreground orphan $NAME"
  done <<< "$CANDIDATES"
fi
python3 -I - "$PUBLISH_ADDRESS" "$PORT" <<'PY'
import socket
import sys

address, port = sys.argv[1:]
family = socket.AF_INET6 if address.startswith("[") else socket.AF_INET
try:
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((address.strip("[]"), int(port)))
except OSError as error:
    sys.exit(f"[inkling] Cannot bind {address}:{port}: {error.strerror}")
PY
for ((ATTEMPT=0; ATTEMPT<=30; ATTEMPT++)); do
  FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
  [[ "$FREE_MIB" =~ ^[0-9]{1,6}$ ]] || die "Invalid free VRAM reading from GPU $GPU"
  (( 10#$FREE_MIB >= 10#$MIN_FREE_MIB )) && break
  (( ATTEMPT < 30 )) || die "Insufficient free VRAM on GPU $GPU ($FREE_MIB MiB)"
  sleep 1
done

printf '[inkling] runtime=%s image=%s checkpoint=%s cache=%q context=%s slots=%s prefill=%s kv=%q draft=%s\n' \
  "$INKLING_RUNTIME" "$IMAGE_ID" "$MODEL_REVISION" "$CACHE_VOLUME" "$MAX_MODEL_LEN" "$MAX_NUM_SEQS" \
  "$MAX_NUM_BATCHED_TOKENS" "$KV_CACHE_DTYPE" "$DSPARK_TOKENS"
if [[ "$DSPARK_TOKENS" == 7 && "$MAX_NUM_BATCHED_TOKENS" != 1024 && "$MAX_NUM_BATCHED_TOKENS" != 1K ]]; then
  echo "[inkling] Nondefault prefill with DSpark. Recheck cached tool replay before deployment."
fi

ARGS=(/models/Inkling-2-Mini --served-model-name "$SERVED_MODEL_ID"
  --host 0.0.0.0 --port 8000 --tensor-parallel-size 1
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" --kv-cache-dtype "$KV_CACHE_DTYPE"
  --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling
  --enable-per-request-metrics --enable-prompt-tokens-details)
[[ -z "${GPU_UTIL:-}" ]] || ARGS+=(--gpu-memory-utilization "$GPU_UTIL")
if (( DSPARK_TOKENS > 0 )); then
  ARGS+=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":$DSPARK_TOKENS,\"draft_sample_method\":\"probabilistic\"}"
    --per-request-spec-decode-metrics summary)
fi

# exec keeps this PID for the docker client, so supervisors can stop inkling-2-mini-$PORT-$PID.
LIFECYCLE_LABEL=()
if [[ -n "${INKLING_LIFECYCLE_ID:-}" ]]; then
  LIFECYCLE_LABEL=(--label "inkling.lifecycle-id=$INKLING_LIFECYCLE_ID")
fi
exec docker run --rm --pull=never --name "inkling-2-mini-$PORT-$$" \
  --label "inkling.port=$PORT" --label "inkling.client-pid=$$" "${LIFECYCLE_LABEL[@]}" \
  --gpus "device=$GPU" --ipc=host -p "$PUBLISH_ADDRESS:$PORT:8000" \
  -v "$MODEL_DIR:/models/Inkling-2-Mini:ro" -v "$CACHE_VOLUME:/root/.cache" \
  -e VLLM_USE_RUST_FRONTEND=1 -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e TRITON_CACHE_DIR=/root/.cache/triton \
  "$IMAGE" "${ARGS[@]}"
