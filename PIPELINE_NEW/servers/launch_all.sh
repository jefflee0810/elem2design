#!/usr/bin/env bash
# Start both services in the background, logging to $LOG_DIR (default PIPELINE_NEW/OUTPUTS/logs).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${LOG_DIR:-$HERE/../OUTPUTS/logs}"
mkdir -p "$LOG_DIR"
nohup bash "$HERE/run_planner.sh" > "$LOG_DIR/planner.log" 2>&1 & echo $! > "$LOG_DIR/planner.pid"
nohup bash "$HERE/run_judge.sh"   > "$LOG_DIR/judge.log"   2>&1 & echo $! > "$LOG_DIR/judge.pid"
echo "planner pid $(cat "$LOG_DIR/planner.pid")  ->  $LOG_DIR/planner.log"
echo "judge   pid $(cat "$LOG_DIR/judge.pid")    ->  $LOG_DIR/judge.log"
echo "both take minutes to load; poll :18010/health and :18011/v1/models"
