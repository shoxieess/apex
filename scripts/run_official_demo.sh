#!/usr/bin/env bash
set -euo pipefail
APEX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APEX_ROOT"
export PYTHONUNBUFFERED=1
APEX_OUTPUT="outputs/official-task15-$(date +%Y%m%d-%H%M%S)"
APEX_EXTRA=()
while (($#)); do
  case "$1" in
    --output) APEX_OUTPUT="$2"; shift 2 ;;
    --output=*) APEX_OUTPUT="${1#*=}"; shift ;;
    *) APEX_EXTRA+=("$1"); shift ;;
  esac
done
uv run --locked python -m uav_search.cli mission \
  --mission-profile configs/official_task15_released_demo.json --launch cabinlake --trace \
  --simulator-settings configs/paper_settings.json --map-mode raycast \
  --output "$APEX_OUTPUT" "${APEX_EXTRA[@]}"
uv run --locked python scripts/verify_trace.py "$APEX_OUTPUT"
uv run --locked python scripts/render_trace.py "$APEX_OUTPUT"
