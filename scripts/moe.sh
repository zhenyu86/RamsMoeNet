#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
entry=run_moe.py
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
py=${RAMS_PYTHON:-python}
command -v "$py" >/dev/null || { echo "Activate your Python environment or set RAMS_PYTHON." >&2; exit 1; }
usage() {
    echo "usage: bash scripts/moe.sh {start|train|status|val|eval} [parallel|both|irdst-h|irstd-uav] [experiment] [options]" >&2
    exit 2
}
action=${1:-}
dataset=${2:-both}
case "$dataset" in
    parallel|both) tags=(IRDST-H IRSTD-UAV) ;;
    irdst-h) tags=(IRDST-H) ;;
    irstd-uav) tags=(IRSTD-UAV) ;;
    *) usage ;;
esac
if (( $# >= 2 )); then shift 2; elif (( $# )); then shift; fi
name=moe-align-01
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
            if [[ ! -s model_data/$tag.pth && ! -s runs/$tag/v8-01/weights/best.pth ]]; then
                echo "Missing initializer model_data/$tag.pth" >&2
                exit 1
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
        if [[ $dataset == parallel ]]; then
            # Run independent jobs. Respect the caller's visible device order.
            devices=${CUDA_VISIBLE_DEVICES-0}
            first=${devices%%,*}
            remaining=${devices#*,}
            second=${remaining%%,*}
            pids=()
            for tag in "${tags[@]}"; do
                gpu=$first
                if [[ $tag == IRSTD-UAV ]]; then gpu=$second; fi
                run=runs/$tag/$name
                cmd=(bash scripts/moe.sh pipeline "${tag,,}" "$name" "$@")
                if [[ $action == start ]]; then
                    CUDA_VISIBLE_DEVICES="$gpu" nohup "${cmd[@]}" </dev/null >>"$run/train.log" 2>&1 &
                else
                    CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" >>"$run/train.log" 2>&1 &
                fi
                pid=$!
                pids+=("$pid")
                echo "$pid" > "$run/train.pid"
                echo "$tag PID $pid GPU $gpu"
            done
            if [[ $action == train ]]; then
                status=0
                for pid in "${pids[@]}"; do wait "$pid" || status=1; done
                exit "$status"
            fi
            exit 0
        fi
        cmd=(bash scripts/moe.sh pipeline "$dataset" "$name" "$@")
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
