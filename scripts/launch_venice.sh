#!/usr/bin/env bash
set -euo pipefail
APEX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$APEX_ROOT/environments/Venice/Vinice_test1.sh" \
  -RenderOffscreen -nosound -NoVSync -unattended -graphicsadapter=0 \
  -ResX=640 -ResY=480 '-ExecCmds=t.MaxFPS 20' "-settings=${APEX_SIMULATOR_SETTINGS:-$APEX_ROOT/settings.json}" "$@"
