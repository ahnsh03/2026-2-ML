#!/usr/bin/env bash
# RGB observer and optional condition changes. Never publishes driving commands.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
command="${1:-help}";[[ $# -eq 0 ]] || shift
case "$command" in
bridge|status)
  "$repo/scripts/shadow.sh" "$command" "$@" ;;
stop)
  "$repo/scripts/online.sh" conditions-stop
  "$repo/scripts/shadow.sh" stop "$@" ;;
start)
  config="${ML_LOCAL_ENV:-$repo/config/local.env}";root_override="${ML_SHADOW_ROOT:-}";gpu_override="${ML_GPU_PROFILE:-}"
  if [[ -f "$config" ]];then set -a;source "$config";set +a;fi
  [[ -z "$root_override" ]] || ML_SHADOW_ROOT="$root_override"
  [[ -z "$gpu_override" ]] || ML_GPU_PROFILE="$gpu_override"
  root="${ML_SHADOW_ROOT:-${ML_OUTPUT_ROOT:-$repo/../outputs}/shadow}"
  manifest="${ML_ONLINE_MANIFEST:-$repo/models/online/current.json}"
  if ! runtime_data="$(python3 - "$repo" "$manifest" <<'PY'
from pathlib import Path
import json,sys
root=Path(sys.argv[1]).resolve();d=json.loads(Path(sys.argv[2]).read_text())
if d['version']!='online-review-runtime-1':raise ValueError('unknown online runtime')
for key in ['perception_release','review_root','event_policy']:
 p=(root/d[key]).resolve();p.relative_to(root)
 if not p.exists():raise ValueError('online artifact missing: '+key)
 print(d[key] if key!='event_policy' else str(p))
if json.loads((root/d['event_policy']).read_text()).get('test_only'):
 raise ValueError('controlled fixture policy cannot be an online release')
PY
)";then echo 'A verified online runtime manifest is required.' >&2;exit 2;fi
  mapfile -t runtime <<< "$runtime_data"
  [[ ${#runtime[@]} -eq 3 ]] || { echo 'A verified online runtime manifest is required.' >&2;exit 2; }
  export ML_PERCEPTION_RELEASE="${runtime[0]}" ML_REVIEW_ROOT="${runtime[1]}"
  compare=false;start_args=()
  for arg in "$@";do if [[ "$arg" == --compare ]];then compare=true;else start_args+=("$arg");fi;done
  primary_flags=();[[ "$compare" == true ]] || primary_flags=(--primary-only)
  "$repo/scripts/shadow.sh" start --record --event-policy "${runtime[2]}" "${primary_flags[@]}" "${start_args[@]}"
  proto="${ML_SIM_PROTO_ROOT:-$repo/../external/morai_grpc_proto}"
  if [[ "${ML_ONLINE_SIM_CONTEXT:-auto}" != off && -d "$proto/morai" ]];then
    image="${ML_SIM_SDK_IMAGE:-ml-simulator-sdk:py311}"
    if ! docker image inspect "$image" >/dev/null 2>&1;then docker build -t "$image" "$repo/docker/simulator-sdk";fi
    session="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["session"])' "$root/active.json")"
    duration="$(python3 -c 'import json,sys;print(min(14460,float(json.load(open(sys.argv[1]))["max_seconds"])+5))' "$session/archive/archive.json")"
    docker run -d --rm --name "ml-online-observer-$(basename "$session")" --label org.ml-online.owner=team-repo \
      -v "$repo":/workspace:ro -v "$proto":/proto:ro -v "$session":/session "$image" \
      python3 /workspace/src/quality_estimation/simulator_observer.py --session /session --seconds "$duration" >"$session/simulator_observer_container.txt"
    echo "Read-only simulator context: $session/simulator_context"
  else echo 'Simulator context: not collected (SDK unavailable or explicitly disabled).';fi ;;
conditions)
  config="${ML_LOCAL_ENV:-$repo/config/local.env}"
  root_override="${ML_SHADOW_ROOT:-}"
  if [[ -f "$config" ]]; then set -a;source "$config";set +a;fi
  [[ -z "$root_override" ]] || ML_SHADOW_ROOT="$root_override"
  root="${ML_SHADOW_ROOT:-${ML_OUTPUT_ROOT:-$repo/../outputs}/shadow}"
  proto="${ML_SIM_PROTO_ROOT:-$repo/../external/morai_grpc_proto}"
  [[ -d "$proto/morai" ]] || { echo 'Set ML_SIM_PROTO_ROOT to the licensed generated SDK Python directory.' >&2;exit 2; }
  mkdir -p "$root";root="$(realpath "$root")"
  exec 9>"$root/conditions.lock";flock -n 9 || { echo 'A condition sweep is already active.' >&2;exit 2; }
  rm -f "$root/SWEEP_STOP"
  image="${ML_SIM_SDK_IMAGE:-ml-simulator-sdk:py311}"
  if ! docker image inspect "$image" >/dev/null 2>&1;then docker build -t "$image" "$repo/docker/simulator-sdk";fi
  name="conditions-$(date -u +%Y%m%dT%H%M%S)-$$"
  exec docker run --rm --name ml-online-conditions --label org.ml-online.owner=team-repo -v "$repo":/workspace:ro -v "$proto":/proto:ro -v "$root":/sessions \
    "$image" python3 /workspace/src/quality_estimation/simulator_conditions.py --output "/sessions/$name" "$@" ;;
conditions-stop)
  config="${ML_LOCAL_ENV:-$repo/config/local.env}";root_override="${ML_SHADOW_ROOT:-}"
  if [[ -f "$config" ]];then set -a;source "$config";set +a;fi
  [[ -z "$root_override" ]] || ML_SHADOW_ROOT="$root_override"
  root="${ML_SHADOW_ROOT:-${ML_OUTPUT_ROOT:-$repo/../outputs}/shadow}"
  mkdir -p "$root";touch "$root/SWEEP_STOP" ;;
*)
  cat <<'TXT'
./scripts/online.sh bridge                    # once, then connect front camera ROS
./scripts/online.sh start --seconds 600        # manual-wheel RGB observer + event clips
./scripts/online.sh start --compare            # additionally log GP/RF controls
./scripts/online.sh status
./scripts/online.sh stop                     # flush clips, stop our weather sweep
./scripts/online.sh conditions --weather 0 1 3 --hours 7 13 21 --dwell 30
./scripts/online.sh conditions-stop            # restore initial weather/hour

Use config/local.env: ML_SHADOW_ROOT, ML_GPU_PROFILE, optional ML_SIM_PROTO_ROOT.
The observer does not change weather or vehicle control. conditions is optional
and changes weather/hour only, while preserving the driver's wheel control.
RGB and clips stay outside Git. Review triggers do not admit training data.
TXT
  ;;
esac
