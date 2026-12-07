#!/usr/bin/env bash
set -euo pipefail
study="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ml="$(cd -- "$study/../.." && pwd)"
root=/mnt/d/MORAI-Experiments/runs/three-round-corrected-20261207
exec docker run --rm --pull=never --network none --cap-drop=ALL --security-opt=no-new-privileges --shm-size=3g --user "$(id -u):$(id -g)" --gpus all \
 -v "$ml/2026-2-ML:/repo:ro" -v "$ml/checkpoints:/checkpoints:ro" \
 -v "$study:/study:ro" -v "$ml/outputs/pilot_20480_20261205/revalidation:/pilot:ro" \
 -v "$ml/outputs/junction_dash_audit_20261207:/corrected:ro" -v /mnt/g/MORAI-Dataset:/archive:ro \
 -v "$root:/storage" -v /mnt/d/MORAI-Experiments/workbench/r4/cache:/storage/replay-cache:ro \
 -e PYTHONPATH=/repo/src:/repo/ros/src/data_collection/src:/repo/ros/src/camera_semantic_perception/src:/pilot -e PYTHONDONTWRITEBYTECODE=1 \
 -e MPLCONFIGDIR=/tmp/mpl -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e PYTHONUNBUFFERED=1 \
 ml-perception:rtx50-cu128 "$@"
