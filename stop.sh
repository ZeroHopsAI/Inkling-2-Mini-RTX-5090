#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8031}"
exec python3 "$SCRIPT_DIR/lifecycle.py" stop "$SCRIPT_DIR" "$PORT"
