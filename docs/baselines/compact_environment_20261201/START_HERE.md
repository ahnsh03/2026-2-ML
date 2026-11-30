# 간소 군집과 개별 IoU 기준 — 결과·그림 시작점

**온라인 기본은 op2 유지다.** 오프라인/온라인이 같은RGB특징·정규화·e-means 중심·IoU 기준을 읽는 구현은 완료했으나, 두 차례 새 위치 확인에서 기준의 선별 이득은 채택 조건을 충족하지 못했다. 야간0.5 또는5군집 기준을 현재 기본으로 사용하지 않는다.

[전체 설명·표·다음 과제](../../experiments/환경군집과_개별_IoU_기준_20261201.md) · [현행 실행](../../guides/온라인_녹화_실행.md) · [실제 포인터](../../../models/online/current.json)

| 근거 | 용도 |
|---|---|
| [새 확인 집계·판정](fresh_v2/results.json) |4구간×6날씨×8시각×5장=960장, 오류156·정상 대리804. 군집 후보89.74% vs 기존100% 회수, 야간 정상 요청29.73% vs 기존27.96%. 미채택. |
| [날씨×시간의 IoU](fresh_v2/05_weather_hour_grid.png) | 사용자 저조도 가설을 확인하는 첫 그림. 실제/추정 IoU와 정상 요청을 함께 봄. |
| [5군집과 시각/날씨 구성](fresh_v2/06_group_tag_overlap.png) | 밝은 외관 군집에도 야간이 포함됨. 시계/날씨 분류 정확도 그림이 아님. |
| [선별 비교](fresh_v2/03_selection_comparison.png) | 기존·공통·군집·0.7·0.5의 같은 분모 비교. |
| [품질 분포·Cal 기준](fresh_v2/02_quality_and_references.png) | 기준은 현재 GP의 예측값에 대한 Cal 정상 참조. 실제 요구 IoU나 확률이 아님. |
| [군집 외관](fresh_v2/01_appearance_groups.png) |4개 RGB 요약과 고정 중심에 따른 그룹. |
| [시각별 요청](fresh_v2/04_hour_stratified_requests.png) | 시각은 사후 평가 태그이며 온라인 입력이 아님. |
| [상관·분모·구간별 통계](fresh_v2/appearance_audit.json) | 보닛 밝기/어두운 비율과 IoU의 연관, 전이 한계. |
| [실패 후 검토](fresh_v2/post_failure_screening.json) | 이미 연F2를 Dev로 사용한819설정. 조건부 이득0개. 공통 기준 가설도 새 확인 전에는 미채택. |

실제 사례 그림은 모두RGB·원래Semantic GT·r3예측·원본 겹침을 함께 담았다.16:9그림이며 GT 픽셀 수/원본·입력 해시를 검증했다. 성공 예시만으로 전체 성능을 설명하지 않는다.

- [야간 정상 대리 요청 해소](fresh_v2/cases/dark_normal_request_removed.png)
- [공통 대비 군집 이득 예시](fresh_v2/cases/group_gain_over_common.png)
- [근거리FN 회수](fresh_v2/cases/near_FN_recalled.png)
- [근거리FP 회수](fresh_v2/cases/near_FP_recalled.png)
- [비도로FP 회수](fresh_v2/cases/offroad_FP_recalled.png)
- [남은 근거리FN 미회수](fresh_v2/cases/remaining_critical_miss.png)
- [사례 원장](fresh_v2/cases/cases.json)

‘정상’은 근거리/비도로 오류 대리 음성이라는 뜻이며 원거리만의 저하를 포함할 수 있다. 사람의 물리적 가시성 정답·안전 보장은 아니다. 같은 지도에서 품질 모델의 새 위치를 분리했으며 인지모델 원 학습 지리의 독립성은 주장하지 않는다. 실제 사람 휠 조작과40계열 GPU는 별도 범위다.


## 실제 ROS 기능 시험 — 미채택 후보의 동작 검증

[전체 기능 보고](native_functional/native_ROS_functional.json) · [60초 실제 시연](native_functional/native_GP_groups_60s_research.mp4) · [영상 원장](native_functional/native_GP_groups_60s_research.json). 영상에는 **RESEARCH CANDIDATE - NOT ADOPTED**를 표시했다. GP 수치·모델 마스크를 GT로 바꾸지 않았고 실제 속도1배의 연속 구간이다.

실제Camera-1 ROS 입력에서1549회 추론, 약1.996Hz·수신→수락 지연P95 약0.220초였다. 별도 저속 주행기는499.15m를 주행했고 순항 정지0회, 최대 경로 이탈0.519m였다. 관찰기는 제어 명령·GT를 사용하지 않았다. 사람의 휠 조작과40계열 실기는 별도다.

원본JPEG3369파일·296,363,741바이트를 검증했고 겹치는 clip을 제외한 고유수신프레임은2959개다. [zero-copy 원장 검증](native_functional/event_RGB_verification.json). 저장된18개 판정anchor는 특징·예측·GP 탐색 계획 모두 수치 차이0으로 [재실행](native_functional/event_anchor_replay.json)됐다. 평상시 원본 파일0개, GT탐색0회, 마지막60초 정상 복귀 후 기록량 증가0을 확인했다. 원본 기록에 GT는 아직 붙지 않았다.

별도로 명시한 정차 인코딩QA는5조건의PNG와 실제ROS JPEG35장을 비교했다. 같은고정중심의 군집은35/35 일치했고 조건별 IoU추정 중앙값 차이 최대0.021이었다. 동시 노출이 아니므로 눈 입자/조명 변화도 포함하며 인코딩만의 인과적 차이를 뜻하지 않는다. [비교 원장](native_functional/native_encoding_comparison.json). 이35장의 명시적QA 저장과 관찰기의 평상시 원본 미저장 범위는 구분한다.

[기록 HUD](native_functional/HUD_native_phase_3.jpg) · [안개 장면의 다른 기준](native_functional/HUD_native_phase_4.jpg) · [정상 복귀](native_functional/HUD_native_normal_after_drive.jpg). 기능 결과는 미채택된 선별 성능 결론을 뒤집지 않는다. 원래 모델·정책은 [재현용 연구 번들](../../../models/review/gp-compact-env-20261201-research/README.md)에 보존했고 기본은 op2다.

[기본 op2 복원 확인](native_functional/default_restoration.json): 현재 포인터 바이트를 유지하고, 복원된 실제 ROS 카메라로 기본 런치49회 추론·사건0·평상시 저장0·정상 종료를 확인했다. 연구용 observer/주행기는 종료했고 기본 GPU 서비스·bridge는 다시 사용할 수 있다.
