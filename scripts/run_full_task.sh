#!/usr/bin/env bash
set -euo pipefail
APEX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APEX_ROOT"
export PYTHONUNBUFFERED=1
exec uv run --locked python -m uav_search.cli mission --mission-profile configs/full_search.json "$@"
