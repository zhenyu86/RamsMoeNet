#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
method=$1
shift
case "$method" in
    unified|moe) ;;
    *) exit 2 ;;
esac
entry="run_$method.py"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
py=${RAMS_PYTHON:-python}
command -v "$py" >/dev/null || { echo "Activate your Python environment or set RAMS_PYTHON." >&2; exit 1; }
usage() {
    echo "usage: bash scripts/$method.sh {start|train|status|val|eval} [both|irdst-h|irstd-uav] [experiment] [options]" >&2
    exit 2
}
action=${1:-}
dataset=${2:-both}
case "$dataset" in
    both) tags=(IRDST-H IRSTD-UAV) ;;
    irdst-h) tags=(IRDST-H) ;;
    irstd-uav) tags=(IRSTD-UAV) ;;
    *) usage ;;
esac
if (( $# >= 2 )); then shift 2; elif (( $# )); then shift; fi
name=$method-01
if (( $# )) && [[ $1 != -* ]]; then name=$1; shift; fi
[[ $name =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || usage
for arg in "$@"; do
    case "$arg" in
        --help|-h) exec "$py" "$entry" --help ;;
        --save_dir*|--match_config*|--init*) usage ;;
    esac
done

evaluate() {
    local mode=$1 split=val
    shift
    if [[ $tag == IRDST-H && $mode == eval ]]; then split=test; fi
    [[ -s $run/weights/best.pth ]] || { echo "Missing trained weight in $run" >&2; return 1; }
    mkdir -p "$run/eval/$split"
    "$py" "$entry" "$mode" "$tag" "$@" --save_dir "$run" 2>&1 | tee "$run/eval/$split/eval.log"
}

case "$action" in
    start|train)
        for tag in "${tags[@]}"; do
            run=runs/$tag/$name
            if [[ $method == moe ]]; then
                src="runs/$tag/v8-01"
                [[ -s $src/weights/best.pth && -s $src/config.json ]] || {
                    echo "Missing v8 source in $src" >&2
                    exit 1
                }
            fi
            [[ ! -e $run ]] || { echo "Experiment exists: $run. Choose another name." >&2; exit 1; }
        done
        for tag in "${tags[@]}"; do
            run=runs/$tag/$name
            mkdir -p "runs/$tag"
            mkdir "$run"
            echo "Queued $tag" > "$run/train.log"
            echo "tail -f $run/train.log"
        done
        cmd=(bash scripts/$method.sh pipeline "$dataset" "$name" "$@")
        if [[ $action == start ]]; then
            nohup "${cmd[@]}" </dev/null >>"runs/${tags[0]}/$name/train.log" 2>&1 &
            pid=$!
            for tag in "${tags[@]}"; do echo "$pid" > "runs/$tag/$name/train.pid"; done
            echo "nohup PID $pid"
        else
            "${cmd[@]}"
        fi
        ;;
    pipeline)
        failed() {
            echo "Failed $run" >> "$run/train.log"
            if [[ $dataset == both && $tag == IRDST-H ]]; then
                echo "Cancelled because $run failed" >> "runs/IRSTD-UAV/$name/train.log"
            fi
        }
        trap failed ERR
        for tag in "${tags[@]}"; do
            run=runs/$tag/$name
            [[ -d $run && ! -e $run/config.json ]] || usage
            {
                echo "Starting $tag"
                # Older Bash treats an empty array as unset under set -u.
                cmd=("$py" "$entry" train "$tag" "$@" --save_dir "$run")
                if [[ $dataset == both && $tag == IRSTD-UAV ]]; then
                    cmd+=(--match_config "runs/IRDST-H/$name/config.json")
                fi
                "${cmd[@]}"
                evaluate eval "$@"
                echo "Finished $run"
            } >> "$run/train.log" 2>&1
        done
        ;;
    status|val|eval)
        for tag in "${tags[@]}"; do
            run=runs/$tag/$name
            echo "$run"
            if [[ $action == status ]]; then
                bash scripts/status.sh "$run"
            else
                evaluate "$action" "$@"
            fi
        done
        ;;
    *) usage ;;
esac
