#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
py=/root/miniforge3/envs/mpr/bin/python
if [[ ! -x $py ]]; then py=$(command -v python); fi
case "${1:-}" in
  irdst-h|irstd-uav) shift; exec "$py" evaluate.py "$@" ;;
  *) echo "usage: bash scripts/eval.sh {irdst-h|irstd-uav} --weights FILE --out_dir DIR --coco_json JSON" >&2; exit 2 ;;
esac
