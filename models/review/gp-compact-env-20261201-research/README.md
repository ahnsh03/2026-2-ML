# 미채택 간소 군집 후보 — 재현용

**온라인 기본이 아니다.** [동결 후 새960장 확인](../../../docs/baselines/compact_environment_20261201/fresh_v2/results.json)에서 주요 오류 보존·야간 정상 요청 감소·같은GP 공통 기준 대비 군집 이득을 충족하지 못했다. [adoption.json](adoption.json)의 `activated=false`, `prospective_gates_passed=false`가 정본이며 [current.json](../../online/current.json)은 op2를 유지한다.

`primary/`는 RGB4/K5·개별 추정IoU 기준, `common_reference/`는 같은 품질/오류GP·환경·guard의 공통 기준 대조다. 두 경로의 모델 바이트와 정책은 원 동결본 그대로다. 품질GP49는 현행과 같고 오류GP69는 재적합한 별도 후보(활성65열)다. 전체 화면 IoU 하나를 추정하며 실제 ROI IoU·SDK시간/날씨·GT는 온라인 입력이 아니다.

실제 ROS 기능 시험의 모델/정책과 저장된 event anchor를 팀원이 재현할 수 있도록 보존했다. 기능 시험 통과는 선별 정책의 채택을 뜻하지 않는다. [버전 manifest](../../online/gp-compact-env-20261201-research.json) · [시험 보고](../../../docs/baselines/compact_environment_20261201/native_functional/native_ROS_functional.json) · [실험 설명](../../../docs/experiments/환경군집과_개별_IoU_기준_20261201.md)

기본 런치나 `current.json`을 이 후보로 바꾸지 않는다. 새 정책을 정하려면 현재 확인을Dev로 재분류하고 다른 새 확인 전에 모델·Cal기준·선택규칙을 다시 동결한다.
