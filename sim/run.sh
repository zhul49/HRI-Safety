#!/usr/bin/env bash
# Run one safety-layer scenario in Isaac Sim through the repo's launcher.
#
#   scripts/safety/run.sh --scenario blocked --layer on
#
# The login shell on this machine exports ROS paths in PYTHONPATH and
# LD_LIBRARY_PATH and sets CUDA_VISIBLE_DEVICES=1. Every run so far was made
# with those unset, so they are unset here too.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$(dirname "$HERE")")"
# An optional first argument names another script in this folder:
#   scripts/safety/run.sh stretch_apple.py --layer on
SCRIPT=run_scenario.py
if [[ "${1:-}" == *.py ]]; then
    SCRIPT="$1"
    shift
fi
exec env -u PYTHONPATH -u LD_LIBRARY_PATH -u CONDA_PREFIX -u CUDA_VISIBLE_DEVICES \
    OMNI_KIT_ACCEPT_EULA=YES HEADLESS=1 \
    "$REPO/src/magicsim/Env/Test/run_with_kit_usd.sh" \
    "$HERE/$SCRIPT" --headless "$@"
