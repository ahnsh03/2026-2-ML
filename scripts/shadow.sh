#!/usr/bin/env bash
# Fixed-model RGB shadow. All state/output stays outside the team checkout.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
profile_override="${ML_GPU_PROFILE:-}";root_override="${ML_SHADOW_ROOT:-}"
config="${ML_LOCAL_ENV:-$repo/config/local.env}"
if [[ -f "$config" ]]; then set -a; source "$config"; set +a; fi
source "$repo/scripts/gpu_profiles.sh"
[[ -z "$profile_override" ]] || ML_GPU_PROFILE="$profile_override"
[[ -z "$root_override" ]] || ML_SHADOW_ROOT="$root_override"
root="${ML_SHADOW_ROOT:-${ML_OUTPUT_ROOT:-$repo/../outputs}/shadow}"
runtime_defaults="$(python3 - "$repo/models/catalog.json" <<'PY'
from pathlib import Path
import json,sys
d=json.load(open(sys.argv[1]));print(d['perception_release']);print(str(Path(d['reference_review_bundle']).parent))
print('true' if d.get('comparison_review_bundles') else 'false')
PY
)"
mapfile -t default_runtime <<< "$runtime_defaults"
perception_release="${ML_PERCEPTION_RELEASE:-${default_runtime[0]}}"
review_root="${ML_REVIEW_ROOT:-${default_runtime[1]}}"
command="${1:-help}";if [[ $# -gt 0 ]]; then shift; fi
usage() {
  cat <<'TXT'
./scripts/shadow.sh demo                       # included image + models
./scripts/shadow.sh start                      # ROS, 10 minutes, 1 RGB/s
./scripts/shadow.sh start --seconds 600 --hz 1  # optional limits
./scripts/shadow.sh start --record --event-policy /path/to/frozen-policy.json
./scripts/shadow.sh start --transport udp      # Windows UDP fallback
./scripts/shadow.sh status
./scripts/shadow.sh stop                       # flush last review window
./scripts/shadow.sh replay /path/to/session    # all original RGB offline
./scripts/shadow.sh replay /path/to/session --processed-only # same live IDs/windows/batches
./scripts/shadow.sh bridge                     # start ROS bridge before GUI setup

One-time: set ML_SHADOW_ROOT in config/local.env to your output drive.
Set ML_GPU_PROFILE=rtx40/rtx50 (or auto); ML_SHADOW_DEVICE=cpu for a CPU check.
Front camera: 1280x720, unchanged fixed extrinsics, Capture Mode OFF.
ROS: 127.0.0.1:9090, /image_jpeg/compressed, Camera-1. Click Connect once.
UDP: destination Windows 127.0.0.1:9291, source9290; Windows py.exe required.
No driving or automatic training admission. stop does not alter vehicle state.
Recording adds 10 Hz original-JPEG clips (5s before/10s after a review trigger).
Recording requires ROS and an explicitly model-bound calibrated event policy.
TXT
}
ensure_bridge() {
  local name="${ML_SHADOW_ROS_CONTAINER:-ml-shadow-ros}" image="${ML_SHADOW_ROS_IMAGE:-${ML_QUALITY_ROS_IMAGE:-ml-quality-ros:noetic}}"
  if docker inspect "$name" >/dev/null 2>&1; then
    if [[ "$(docker inspect -f '{{index .Config.Labels "org.ml-shadow.owner"}}' "$name")" != team-repo ]]; then
      echo "[ERROR] $name is not managed by this script; choose ML_SHADOW_ROS_CONTAINER." >&2;return 1
    fi
    if [[ "$(docker inspect -f '{{.Image}}' "$name")" != "$(docker image inspect -f '{{.Id}}' "$image")" ]]; then
      echo "[ERROR] $name uses an older ROS image. Stop the session and recreate the bridge with $image." >&2
      return 1
    fi
    # A persistent bridge must archive into the same volume the worker reads.
    if ! docker inspect -f '{{json .Mounts}}' "$name" | python3 -c '
import json,os,sys
mounts={m["Destination"]:os.path.realpath(m["Source"]) for m in json.load(sys.stdin)}
expected={"/workspace":os.path.realpath(sys.argv[1]),"/shadow":os.path.realpath(sys.argv[2])}
if any(mounts.get(k)!=v for k,v in expected.items()):
    print("[ERROR] Existing ROS bridge uses a different checkout/output root. Restore its configuration or choose a distinct ML_SHADOW_ROS_CONTAINER before connecting the simulator.",file=sys.stderr)
    sys.exit(1)
' "$repo" "$root"; then return 1; fi
    if [[ "$(docker inspect -f '{{.State.Running}}' "$name")" != true ]]; then docker start "$name" >/dev/null; fi
  else
    if ! docker image inspect "$image" >/dev/null 2>&1; then docker build -f "$repo/docker/online-ros/Dockerfile" -t "$image" "$repo"; fi
    docker run -d --name "$name" --label org.ml-shadow.owner=team-repo -p "${ML_SHADOW_ROS_PORT:-9090}":9090 \
      -v "$repo":/workspace:ro -v "$root":/shadow "$image" >/dev/null
  fi
  bridge="$name"
}
resolve_runtime() {
  ml_resolve_gpu_profile "${ML_GPU_PROFILE:-auto}";device="${ML_SHADOW_DEVICE:-cuda}";gpu=()
  if [[ "$device" == cuda ]]; then gpu=(--gpus all); elif [[ "$device" != cpu ]]; then echo '[ERROR] device must be cpu or cuda' >&2;return 1; fi
}
run_worker() {
  local archive="$1" output="$2";shift 2
  local comparisons=(--gp-bundle "$review_root/GP_only" --rf-bundle "$review_root/RF_only")
  if [[ "${replay_primary_only:-false}" == true ]] ||
     [[ "$review_root" == "${default_runtime[1]}" && "${default_runtime[2]}" == false ]];then comparisons=();fi
  docker run --rm "${gpu[@]}" --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/workspace/src -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 \
    -v "$repo":/workspace:ro -v "$archive":/archive:ro -v "$output":/result -w /workspace \
    "$ML_RESOLVED_IMAGE" python3 -m quality_estimation.shadow_worker --archive /archive --output /result/review \
    --perception-release "$perception_release" --bundle "$review_root/primary" \
    "${comparisons[@]}" --device "$device" "$@"
}
case "$command" in
help|-h|--help) usage ;;
bridge)
  mkdir -p "$root";root="$(realpath "$root")";ensure_bridge;echo "ROS bridge: $bridge, port ${ML_SHADOW_ROS_PORT:-9090}" ;;
demo)
  resolve_runtime;mkdir -p "$root";out="$root/demo-$(date -u +%Y%m%dT%H%M%S)-$$";mkdir "$out"
  run_worker "$repo/models/examples" "$out";echo "Output: $out" ;;
replay)
  [[ $# -ge 1 && $# -le 3 ]] || { usage;exit 2; };resolve_runtime
  source_session="$(realpath "$1")";shift;processed=false;current_model=false
  for arg in "$@";do case "$arg" in --processed-only)processed=true;;--current-model)current_model=true;;*)usage;exit 2;;esac;done
  archive="$source_session/archive";[[ -f "$source_session/rgb.jsonl" ]] && archive="$source_session"
  [[ -f "$archive/rgb.jsonl" ]] || { echo '[ERROR] RGB archive missing' >&2;exit 1; }
  context="$source_session/review/context.json"
  if [[ ! -f "$context" && -f "$source_session/../review/context.json" ]]; then source_session="$(realpath "$source_session/..")";context="$source_session/review/context.json";fi
  replay_window=100;replay_fraction=.1
  if [[ -f "$context" ]]; then
    read -r replay_window replay_fraction < <(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print(d["window"],d["budget_fraction"])' "$context")
    if [[ "$current_model" != true ]];then
      replay_runtime="$(PYTHONPATH="$repo/src" python3 "$repo/src/quality_estimation/runtime_catalog.py" --context "$context")"
      mapfile -t replay_config <<< "$replay_runtime"
      perception_release="${replay_config[0]}";review_root="${replay_config[1]}";replay_primary_only="${replay_config[2]}"
    fi
  fi
  mkdir -p "$root";out="$root/replay-$(date -u +%Y%m%dT%H%M%S)-$$";mkdir "$out";manifest_flags=()
  if [[ "$processed" == true ]]; then
    [[ -f "$source_session/review/processed_rgb.jsonl" ]] || { echo '[ERROR] Exact live population missing' >&2;exit 1; }
    cp "$source_session/review/processed_rgb.jsonl" "$out/processed_source.jsonl"
    PYTHONPATH="$repo/src" python3 "$repo/src/quality_estimation/shadow_replay.py" --review "$source_session/review" --output "$out/batch_plan.json"
    manifest_flags=(--manifest /result/processed_source.jsonl --replay-batches /result/batch_plan.json)
  fi
  run_worker "$archive" "$out" --window "$replay_window" --fraction "$replay_fraction" "${manifest_flags[@]}"
  if [[ "$processed" == true && "$current_model" != true ]];then
    if python3 - "$source_session/review/run.json" <<'PY'
import json,sys
with open(sys.argv[1])as f:sealed=json.load(f).get('artifact_sha256')
sys.exit(0 if sealed is not None else 1)
PY
    then
      docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
        -e PYTHONPATH=/workspace/src -v "$repo":/workspace:ro -v "$source_session":/recorded:ro -v "$out":/result \
        -w /workspace "$ML_RESOLVED_IMAGE" python3 -B -m quality_estimation.shadow_compare \
        --live /recorded/review --replay /result/review --output /result/exact_replay.json
    else echo 'Legacy source has no sealed output inventory; automatic integrity comparison is unavailable.';fi
  fi
  echo "Output: $out" ;;

status|stop)
  [[ -f "$root/active.json" ]] || { echo 'No recorded shadow session.';exit 0; }
  mapfile -t state < <(python3 - "$root/active.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]));print(s['session']);print(s['worker_container']);print(s['transport'])
PY
)
  session="${state[0]}";worker="${state[1]}"
  if [[ "$command" == stop ]]; then
    if [[ -d "$session/archive" ]]; then touch "$session/archive/STOP"; fi
    # A failed/missing receiver must not leave an idle GPU worker behind.
    for ((i=0;i<40;i++)); do
      [[ -f "$session/archive/receiver_done.json" ]] && break
      [[ "$(docker inspect -f '{{.State.Running}}' "$worker" 2>/dev/null || true)" != true ]] && break
      sleep .25
    done
    if [[ -d "$session/archive" && ! -f "$session/archive/receiver_done.json" ]]; then touch "$session/archive/STOP_WORKER"; fi
    for ((i=0;i<80;i++)); do
      [[ "$(docker inspect -f '{{.State.Running}}' "$worker" 2>/dev/null || true)" != true ]] && break
      sleep .25
    done
  fi
  python3 - "$session" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);print('Session:',p)
for name in ['archive/receiver_status.json','review/status.json']:
 q=p/name
 if q.exists():print(name,json.dumps(json.loads(q.read_text()),ensure_ascii=False))
PY
  docker inspect -f 'Worker running: {{.State.Running}}; exit: {{.State.ExitCode}}' "$worker" 2>/dev/null || true ;;
start)
  transport=ros;seconds=600;hz=1;window=100;record=false;event_policy="";event_flags=();receiver_flags=();primary_only=false
  if [[ "$review_root" == "${default_runtime[1]}" && "${default_runtime[2]}" == false ]];then primary_only=true;fi
  while [[ $# -gt 0 ]]; do
    case "$1" in --transport) transport="$2";shift 2;;--seconds)seconds="$2";shift 2;;--hz)hz="$2";shift 2;;--window)window="$2";shift 2;;--record)record=true;shift;;--event-policy)event_policy="$2";shift 2;;--primary-only)primary_only=true;shift;;*) echo "Unknown option: $1" >&2;exit 2;;esac
  done
  python3 - "$seconds" "$hz" "$window" <<'PY'
import sys
s,h,w=map(float,sys.argv[1:]);assert 0<s<=14400 and 0<h<=20 and 1<=w<=1000 and w==int(w),'Invalid bounded duration/rate/window'
PY
  [[ "$transport" == ros || "$transport" == udp ]] || { echo 'transport must be ros or udp' >&2;exit 2; }
  if [[ "$record" == true ]]; then
    [[ "$transport" == ros && -f "$event_policy" ]] || { echo 'Recording requires ROS and an existing --event-policy file.' >&2;exit 2; }
  elif [[ -n "$event_policy" ]]; then echo '--event-policy requires --record.' >&2;exit 2; fi
  mkdir -p "$root";root="$(realpath "$root")"
  if [[ -f "$root/active.json" ]]; then
    old="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["worker_container"])' "$root/active.json")"
    [[ "$(docker inspect -f '{{.State.Running}}' "$old" 2>/dev/null || true)" != true ]] || { echo 'Shadow already running; use status/stop.' >&2;exit 1; }
  fi
  resolve_runtime
  if [[ "$transport" == ros ]]; then ensure_bridge; else command -v py.exe >/dev/null;[[ "$root" == /mnt/* ]] || { echo 'UDP output must be a Windows-mounted drive.' >&2;exit 1; };fi
  name="$(date -u +%Y%m%dT%H%M%S)-$$";session="$root/$name";mkdir "$session";worker="ml-shadow-worker-$name"
  if [[ "$record" == true ]]; then cp "$event_policy" "$session/event_policy.json";event_flags=(--event-policy /session/event_policy.json);fi
  comparison_flags=()
  if [[ "$primary_only" != true ]]; then comparison_flags=(--gp-bundle "$review_root/GP_only" --rf-bundle "$review_root/RF_only");fi
  # The worker initializes before the receiver starts, avoiding startup losses.
  maximum="$(python3 -c 'import sys;print(float(sys.argv[1])+120)' "$seconds")"
  docker run -d --rm --name "$worker" --label org.ml-shadow.owner=team-repo "${gpu[@]}" --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace/src -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 \
    -v "$repo":/workspace:ro -v "$session":/session -w /workspace "$ML_RESOLVED_IMAGE" \
    bash -c 'set -o pipefail; python3 -u -m quality_estimation.shadow_worker "$@" 2>&1 | tee /session/worker.log' _ \
    --archive /session/archive --output /session/review --perception-release "$perception_release" \
    --bundle "$review_root/primary" "${comparison_flags[@]}" \
    --device "$device" --watch --maximum-seconds "$maximum" --window "$window" "${event_flags[@]}" >/dev/null
  python3 - "$root/active.json" "$session" "$worker" "$transport" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(session=sys.argv[2],worker_container=sys.argv[3],transport=sys.argv[4]),indent=2)+'\n');t.replace(p)
PY
  ready=false
  for ((i=0;i<120;i++)); do
    if [[ -f "$session/review/READY.json" ]]; then ready=true;break;fi
    [[ "$(docker inspect -f '{{.State.Running}}' "$worker" 2>/dev/null || true)" == true ]] || break
    sleep .25
  done
  if [[ "$ready" != true ]]; then
    if [[ -f "$session/worker.log" ]]; then cat "$session/worker.log" >&2; else docker logs "$worker" >&2 2>/dev/null || true; fi
    echo 'Worker did not become ready. Inspect the session before restarting.' >&2
    exit 1
  fi
  if [[ "$transport" == ros ]]; then
    relative="${session#"$root"/}"
    if [[ "$record" == true ]]; then receiver_flags=(--trigger-journal "/shadow/$relative/review/triggers.jsonl" --min-free-bytes "${ML_MIN_FREE_BYTES:-21474836480}");fi
    docker exec -d "$bridge" bash -lc 'source /opt/ros/noetic/setup.bash; export PYTHONPATH=/workspace/src:$PYTHONPATH; log="$1";shift; exec python3 -m quality_estimation.ros_rgb_archive "$@" >"$log" 2>&1' _ \
      "/shadow/$relative/receiver.log" --output "/shadow/$relative/archive" --seconds "$seconds" --capture-hz "$hz" --topic "${ML_SHADOW_TOPIC:-/image_jpeg/compressed}" "${receiver_flags[@]}"
  else
    cp "$repo/src/quality_estimation/camera_udp.py" "$session/camera_udp.py"
    cp "$repo/scripts/launch_windows_receiver.py" "$session/launch_receiver.py"
    py.exe -3 "$(wslpath -w "$session/launch_receiver.py")" --session "$(wslpath -w "$session")" --seconds "$seconds" --hz "$hz" >"$session/receiver_launcher.pid"
  fi
  for ((i=0;i<40;i++)); do [[ -f "$session/archive/archive.json" ]] && break;sleep .1;done
  if [[ ! -f "$session/archive/archive.json" ]]; then
    mkdir -p "$session/archive";touch "$session/archive/STOP_WORKER"
    echo "Receiver did not initialize; inspect $session/receiver.log and status." >&2;exit 1
  fi
  echo "Started $transport shadow: $session";echo './scripts/shadow.sh status   |   ./scripts/shadow.sh stop' ;;
*)usage;exit 2;;
esac
