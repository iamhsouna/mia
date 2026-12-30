#!/usr/bin/env bash
# Launch ./start.sh detached in the background (logs to MIA_LOG_FILE, default /tmp/mia_start.log).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f .env ]; then
    cp .env.example .env
    echo "No .env found — created one from .env.example."
    echo "Edit it (model paths, context, GPU memory) and run ./run.sh again."
    exit 1
fi

LOG_FILE="${MIA_LOG_FILE:-/tmp/mia_start.log}"
nohup ./start.sh > "$LOG_FILE" 2>&1 < /dev/null &
pid=$!
echo "Started mia in background (pid $pid). Logs: $LOG_FILE"
