#!/usr/bin/env bash
set -euo pipefail
run=${1:?missing experiment directory}
log="$run/train.log"
[[ -d $run ]] || { echo "Unknown experiment: $run" >&2; exit 1; }
if [[ -f $run/train.pid ]]; then
    pid=$(cat "$run/train.pid")
    ps -p "$pid" -o pid,etime,stat,comm || echo "PID $pid is no longer running."
fi
if [[ -f $run/summary.json ]]; then cat "$run/summary.json"; fi
if [[ -f $log ]]; then tail -n 8 "$log"; fi
