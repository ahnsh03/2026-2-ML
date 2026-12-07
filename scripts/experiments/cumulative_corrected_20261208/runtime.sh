#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ml="$(cd -- "$here/../.." && pwd)"
old=/mnt/d/MORAI-Experiments/runs/three-round-corrected-20261207
new=/mnt/d/MORAI-Experiments/runs/cumulative-corrected-20261208
case "$1" in train|pack|score|evaluate|audit|queue_runner) ;; *) exit 2;; esac
exec docker run --rm --pull=never --network none --cap-drop=ALL --security-opt=no-new-privileges --shm-size=3g --user "$(id -u):$(id -g)" --gpus all \
-v "$ml/2026-2-ML:/repo:ro" -v "$ml/checkpoints:/checkpoints:ro" -v "$here:/cumulative:ro" -v "$ml/outputs/three_round_corrected_20261207:/study:ro" -v "$ml/outputs/pilot_20480_20261205/revalidation:/pilot:ro" -v "$ml/outputs/junction_dash_audit_20261207:/corrected:ro" -v /mnt/g/MORAI-Dataset:/archive:ro \
-v "$old:/storage:ro" -v "$new:/bank" -v "$old/new-cache:/bank/new-cache:ro" -v /mnt/d/MORAI-Experiments/workbench/r4/cache:/bank/replay-cache:ro \
-e PYTHONPATH=/cumulative:/study:/repo/src:/repo/ros/src/data_collection/src:/repo/ros/src/camera_semantic_perception/src:/pilot -e PYTHONDONTWRITEBYTECODE=1 -e MPLCONFIGDIR=/tmp/mpl -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e PYTHONUNBUFFERED=1 \
ml-perception:rtx50-cu128 python3 -u "/cumulative/$1.py" "${@:2}"
