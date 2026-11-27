#!/usr/bin/env bash
set -euo pipefail
APEX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UE_ROOT="${UE_ROOT:-/home/shox/UnrealEngine-4.27}"
AIRSIM_BLOCKS_PROJECT="${AIRSIM_BLOCKS_PROJECT:-/home/shox/project/AirSimAG/Unreal/Environments/Blocks/Blocks.uproject}"
exec "$UE_ROOT/Engine/Binaries/Linux/UE4Editor" "$AIRSIM_BLOCKS_PROJECT" \
  -game -RenderOffscreen -nosound -NoSplash -NoVSync -unattended \
  -ResX=640 -ResY=480 -graphicsadapter=0 \
  "-settings=$APEX_ROOT/settings.json" "$@"
