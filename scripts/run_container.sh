#!/usr/bin/env bash
# 인지 모델 학습 이미지에서 이 레포의 코드를 실행한다 (추론·시각화·export).
# 인지 모듈과 TwinLiteNet+ 원본(서브모듈)은 이 레포 안에 있다. 데이터·체크포인트만 밖에서 마운트한다.
#
# 사용 예:
#   scripts/run_container.sh python3 -m visualization.visualize_inference --help
#
# 경로와 이미지 이름은 config/local.env(Git 제외)에서 읽는다.
# 처음 한 번 config/local.env.example을 복사해 자기 PC 경로로 채운다.
# 자세한 설명은 docs/guides/개발환경.md 를 본다.
set -euo pipefail

ML_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
gpu_profile_override="${ML_GPU_PROFILE:-}"
archive_root_override="${ML_MORAI_ARCHIVE_ROOT:-}"
CONFIG="${ML_LOCAL_ENV:-$ML_REPO/config/local.env}"
if [[ -f "$CONFIG" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$CONFIG"
  set +a
fi
ML_WS="${ML_WS:-$(dirname "$ML_REPO")}"
ML_OUTPUT_ROOT="${ML_OUTPUT_ROOT:-$ML_WS/outputs}"
storage="${ML_DEFAULT_STORAGE:-legacy}"
if [[ "${1:-}" == --storage ]]; then
  storage="${2:-}"
  shift
  if (( $# )); then shift; fi
fi
case "$storage" in
  archive|workbench|capture|legacy) ;;
  *) echo "[ERROR] --storage or ML_DEFAULT_STORAGE must be archive, workbench, capture or legacy" >&2; exit 2 ;;
esac

if [[ $# -eq 0 ]]; then
  echo "usage: $0 [--storage archive|workbench|capture|legacy] <command...>" >&2
  echo "  e.g. $0 python3 -m visualization.visualize_inference --help" >&2
  exit 2
fi

source "$ML_REPO/scripts/gpu_profiles.sh"
ml_resolve_gpu_profile "${gpu_profile_override:-${ML_GPU_PROFILE:-auto}}"
PERCEPTION_IMAGE="$ML_RESOLVED_IMAGE"

missing=()
for name in PERCEPTION_CKPT_ROOT PERCEPTION_IMAGE; do
  if [[ -z "${!name:-}" ]]; then
    missing+=("$name")
  fi
done
if ((${#missing[@]})); then
  echo "[ERROR] 설정이 없습니다: ${missing[*]}" >&2
  echo "        config/local.env.example을 config/local.env로 복사해 채우세요" >&2
  exit 1
fi
if [[ ! -f "$ML_REPO/third_party/TwinLiteNetPlus/model/model.py" ]]; then
  echo "[ERROR] TwinLiteNet+ 서브모듈이 없습니다: git submodule update --init third_party/TwinLiteNetPlus" >&2
  exit 1
fi

input_mounts=()
input_roots=()
mount_input() {
  local path="$1" target="$2" resolved
  if [[ -z "$path" ]] || ! resolved="$(realpath -e -- "$path")" || [[ ! -d "$resolved" ]]; then
    echo "[ERROR] 읽기 전용 입력 폴더를 찾을 수 없습니다 ($target): $path" >&2
    return 1
  fi
  if [[ "/${path,,}/" == */.quarantine/* || "/${resolved,,}/" == */.quarantine/* ]]; then
    echo "[ERROR] 격리 폴더는 실험 입력으로 사용할 수 없습니다: $path" >&2
    return 1
  fi
  input_mounts+=(-v "$resolved:$target:ro")
  input_roots+=("$resolved")
  echo "[INPUT]  $resolved -> $target (ro)" >&2
}

mount_input "$PERCEPTION_CKPT_ROOT" /ckpt
case "$storage" in
  legacy)
    mount_input "${PERCEPTION_DATA:-}" /data
    input_mounts+=(-e PERCEPTION_DATA=/data)
    ;;
  capture)
    mount_input "${ML_DATA_ROOT:-}" /data
    input_mounts+=(-e ML_DATA_ROOT=/data)
    ;;
  archive)
    archive_root="${archive_root_override:-${ML_MORAI_ARCHIVE_ROOT:-}}"
    mount_input "$archive_root" /archive
    if [[ ! -f "$archive_root/audits/closeout.json" || ! -f "$archive_root/catalog/files.sqlite" ]]; then
      echo "[ERROR] 검증된 MORAI 정본을 찾을 수 없습니다: $archive_root" >&2
      exit 1
    fi
    input_mounts+=(-e ML_MORAI_ARCHIVE_ROOT=/archive)
    ;;
  workbench)
    workbench="${ML_MORAI_WORKBENCH_ROOT:-}"
    confirmation="${ML_MORAI_WORKBENCH_CONFIRMATION:-}"
    workbench_run="${ML_MORAI_WORKBENCH_RUN:-}"
    mount_input "$workbench" /workbench
    mount_input "${ML_MORAI_WORKBENCH_CACHE:-}" /cache
    mount_input "$confirmation" /data/e/ml_downstream_validation_20261202/confirmation
    mount_input "$workbench_run" /workbench-run
    for path in "$workbench"/{new,replay,confirmation,retention}.jsonl "$workbench_run/_SUCCESS"; do
      if [[ ! -f "$path" ]]; then
        echo "[ERROR] r4 작업 세트 입력이 없습니다: $path" >&2
        exit 1
      fi
    done
    ;;
esac

if [[ "$storage" != legacy ]]; then
  output_root="$(realpath -m -- "$ML_OUTPUT_ROOT")"
  if [[ "/${output_root,,}/" == */.quarantine/* ]]; then
    echo "[ERROR] 격리 폴더는 실험 출력으로 사용할 수 없습니다: $ML_OUTPUT_ROOT" >&2
    exit 1
  fi
  for path in "${input_roots[@]}"; do
    if [[ "$output_root/" == "$path/"* || "$path/" == "$output_root/"* ]]; then
      echo "[ERROR] 읽기 전용 입력과 출력 경로가 겹칩니다: $path" >&2
      exit 1
    fi
  done
fi
mkdir -p "$ML_OUTPUT_ROOT"

echo "[GPU]    $ML_RESOLVED_PROFILE -> $PERCEPTION_IMAGE" >&2
echo "[OUTPUT] $ML_OUTPUT_ROOT -> /outputs (rw)" >&2

tty_flags=()
if [[ -t 0 && -t 1 ]]; then
  tty_flags=(-it)
fi

# 결과 파일이 root 소유가 되지 않도록 호스트 사용자로 실행한다.
# 이미지의 /root 는 다른 사용자가 들어갈 수 없으므로 마운트는 /root 밖에 둔다.
exec docker run --rm "${tty_flags[@]}" --gpus all --shm-size 8g \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -v "$ML_REPO":/ml:ro \
  -v "$ML_OUTPUT_ROOT":/outputs:rw \
  "${input_mounts[@]}" \
  -e PERCEPTION_CKPT_ROOT=/ckpt \
  -e ML_OUTPUT_ROOT=/outputs \
  -e PYTHONPATH=/ml/src \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e ML_GPU_PROFILE="$ML_RESOLVED_PROFILE" \
  -w /ml \
  "$PERCEPTION_IMAGE" "$@"
