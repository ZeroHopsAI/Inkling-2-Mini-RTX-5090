#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
export PORT="${PORT:-8031}"
exec python3 "$SCRIPT_DIR/lifecycle.py" start "$SCRIPT_DIR" "$PORT" "${SERVED_MODEL_ID:-$MODEL_ID}"
