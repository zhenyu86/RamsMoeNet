#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
py=/root/miniforge3/envs/mpr/bin/python
if [[ ! -x $py ]]; then py=$(command -v python); fi
usage() {
    echo "usage: bash scripts/v8.sh {start|train|status|val|eval} [irdst-h|irstd-uav] [experiment] [options]" >&2
    exit 2
}
action=${1:-}
dataset=${2:-irstd-uav}
case "$dataset" in
    irdst-h) tag=IRDST-H; init=runs/IRDST-H/v7-01/weights/best.pth; split=test ;;
    irstd-uav) tag=IRSTD-UAV; init=runs/IRSTD-UAV/v7-01/weights/best.pth; split=val ;;
    *) usage ;;
esac
if (( $# >= 2 )); then shift 2; elif (( $# )); then shift; fi
name=v8-01
if [[ $action == start || $action == train ]]; then name=v8-02; fi
if (( $# )) && [[ $1 != -* ]]; then name=$1; shift; fi
[[ $name =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || usage
run="runs/$tag/$name"
for arg in "$@"; do
    case "$arg" in
        --help|-h) exec "$py" run_v8.py --help ;;
        --save_dir|--save_dir=*|--init|--init=*) usage ;;
    esac
done

evaluate() {
    local mode="$1"
    shift
    if [[ $mode == val ]]; then split=val; fi
    [[ -s $run/weights/best.pth ]] || { echo "Missing trained weight in $run" >&2; return 1; }
    mkdir -p "$run/eval/$split"
    "$py" run_v8.py "$mode" "$tag" "$@" --save_dir "$run" 2>&1 | tee "$run/eval/$split/eval.log"
}
case "$action" in
    status) exec bash scripts/status.sh "$run" ;;
    start|train)
        [[ -s $init ]] || { echo "Missing initial weights: $init" >&2; exit 1; }
        mkdir -p "runs/$tag"
        mkdir "$run" || { echo "Experiment exists. Use another name." >&2; exit 1; }
        echo "Experiment: $PWD/$run"
        cmd=(bash scripts/v8.sh pipeline "$dataset" "$name" "$@")
        if [[ $action == start ]]; then
            nohup "${cmd[@]}" </dev/null >"$run/train.log" 2>&1 &
            pid=$!
            echo "$pid" >"$run/train.pid"
            echo "nohup PID: $pid"
            echo "tail -f $run/train.log"
            echo "Results: $run/eval/$split/comparison.csv"
        else
            "${cmd[@]}" 2>&1 | tee "$run/train.log"
        fi
        ;;
    pipeline)
        [[ -d $run && ! -e $run/config.json ]] || usage
        trap 'echo "Pipeline failed. See $run/train.log" >&2' ERR
        "$py" run_v8.py train "$tag" --init "$init" "$@" --save_dir "$run"
        evaluate eval "$@"
        echo "Finished: $run/eval/$split/comparison.csv"
        ;;
    val|eval) evaluate "$action" "$@" ;;
    *) usage ;;
esac
