#!/usr/bin/env bash
set -euo pipefail
APEX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APEX_ROOT"
export PYTHONUNBUFFERED=1
if [[ ! -f environments/Venice/Vinice_test1/Binaries/Linux/Vinice_test1-Linux-Shipping ]]; then
  uv run --locked python scripts/download_environment.py --scene Venice
fi
exec uv run --locked python -m uav_search.cli mission \
  --mission-profile configs/paper_umbrella_demo.json \
  --tasks uav_search/task_map/rl_tasks.json --launch venice --map-mode source \
  --simulator-settings configs/paper_settings.json "$@"
