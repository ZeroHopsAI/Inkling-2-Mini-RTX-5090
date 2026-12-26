#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

fetch="$SCRIPT_DIR/scripts/fetch_model.py"
if [[ "${1:-}" == --verify && "$#" == 1 ]]; then
  exec python3 -I "$fetch" --verify "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_DIR"
fi
if (( $# )); then
  echo "Usage: $0 [--verify]" >&2
  exit 2
fi
command -v docker >/dev/null || { echo "[inkling] Docker is required" >&2; exit 1; }
command -v python3 >/dev/null || { echo "[inkling] Python 3 is required" >&2; exit 1; }
command -v flock >/dev/null || { echo "[inkling] flock is required" >&2; exit 1; }

mkdir -p "$MODEL_DIR"
[[ -w "$MODEL_DIR" && -x "$MODEL_DIR" ]] || {
  echo "[inkling] Checkpoint directory is not writable: $MODEL_DIR" >&2
  exit 1
}
# Keep the entire installer serialized, including image and volume operations.
exec 9>>"$MODEL_DIR/.install.lock"
flock -x 9
docker_root="$(docker info --format '{{.DockerRootDir}}')"
docker_storage=()
if [[ -n "$docker_root" ]]; then
  endpoint="${DOCKER_HOST:-}"
  if [[ -n "${DOCKER_CONTEXT:-}" || -z "$endpoint" ]]; then
    endpoint="$(docker context inspect --format '{{.Endpoints.docker.Host}}')" || endpoint=""
  fi
  if [[ "$endpoint" == unix://* ]]; then
    docker_storage=(--docker-root "$docker_root")
    if docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
      docker_storage+=(--image-present)
    fi
  fi
fi
if (( ! ${#docker_storage[@]} )); then
  echo "[inkling] Docker storage is remote or unknown. Check free space on the daemon host." >&2
fi
python3 -I "$fetch" --preflight "${docker_storage[@]}" "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_DIR"

docker pull "$BASE_IMAGE"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp ${HF_TOKEN:+-e HF_TOKEN} \
  -v "$MODEL_DIR:/model" -v "$fetch:/opt/fetch_model.py:ro" \
  --entrypoint python3 "$BASE_IMAGE" -I /opt/fetch_model.py "$MODEL_REPO" "$MODEL_REVISION" /model
if [[ -n "$IMAGE_PATCH" ]]; then
  docker build --pull=false --network=none --build-arg BASE_IMAGE="$BASE_IMAGE" \
    --build-arg PATCH="$IMAGE_PATCH" --label "inkling.base-image=$BASE_IMAGE" \
    --label "inkling.planner-sha256=$PLANNER_SHA256" -t "$IMAGE" "$SCRIPT_DIR/image"
fi
docker volume create "$CACHE_VOLUME" >/dev/null
echo "[inkling] installed $MODEL_REPO@$MODEL_REVISION into $MODEL_DIR with $IMAGE"
