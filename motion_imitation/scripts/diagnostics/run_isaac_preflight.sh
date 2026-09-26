#!/usr/bin/env bash
set -euo pipefail

CONTAINER="${ISAAC_CONTAINER:-isaac-lab-fixed}"
REPO="/workspace/IEA_G1"
PYTHON="/workspace/isaaclab/_isaac_sim/python.sh"
SCRIPT="motion_imitation/scripts/diagnostics/isaac_preflight.py"

if ! docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null | grep -qx true; then
    echo "Isaac container is not running: $CONTAINER" >&2
    exit 1
fi

exec docker exec -i \
    --workdir "$REPO" \
    "$CONTAINER" \
    "$PYTHON" \
    "$SCRIPT"
