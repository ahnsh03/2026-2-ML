# 간소 환경군집·개별 IoU 기준의 근거

**두 차례 새 확인에서 모두 미채택, 온라인 기본은 op2 유지다.** [결론·그림 시작점](START_HERE.md)을 먼저 본다. 루트 파일과 `figures/`는1차 열린 개발 이력, [fresh_v1](fresh_v1/results.json)은1차 새960장 미채택, [followup_v2](followup_v2/Dev_summary.json)는 후속 열린 Dev480장, [fresh_v2](fresh_v2/results.json)는 후속 새960장 미채택 근거다. 자료 역할을 섞어 성능 향상으로 인용하지 않는다. [전체 실험](../../experiments/환경군집과_개별_IoU_기준_20261201.md)에서 질문·선택 이력·한계를 확인한다.

| 파일 | 확인할 내용 |
|---|---|
| [고정 IoU 기준](frozen_IoU_reference.json) | RGB K5별 기준·Cal 정상 수·축소·모델/정답 해시 |
| [Dev 집계](Dev_summary.json) | 최근 Dev/과거 Dev의 오류 회수·정상 요청·도로별 분모 |
| [군집 수·가중식 대조](Dev_matched_K_ablation.json) | 같은 GP/RGB4에서 밝기3그룹·K3/K4/K5·연속식 비교 |
| [선택 이력](selection_history.json) | 자동 가중식 후보와 확인 전 이산 후보 우선 수정 |
| [예산 상한](Dev_window_quota_bound.json) | 도로별10% 예산 때문에 전체 회수율이 낮아지는 구조 |
| [실제 RGB 재현](RGB_runtime_parity.json) | CPU/GPU·JPEG 변환·특징·군집·임계·판정 동일성 |
| [ROS 재생 기록](ROS_replay_functional.json) | 실제 원본 JPEG 기록·정상 복귀·idle 파일 없음 |
| [시간·날씨 진단](Dev_time_weather.json) | 균형 Dev격자. 시각/날씨는 온라인 입력이 아님 |
| [그림 원장](figure_manifest.json) | 아래 실제 그림들의 해시와 범위 |

[군집 예시](figures/Cal_K5_appearance_gallery_v2.png)는 Cal 정상 대리 장면 중 중심에 가까운 예다. 안개 야간이 밝은 외관 군집에 들어가므로 군집에 시계/날씨 이름을 부여하지 않는다. [같은 Cal 위치의 주야간](figures/Cal_same_road_day_dark_v1.png), [Dev 시간·날씨별 IoU와 오류](figures/Dev_time_weather_v1.png)를 함께 본다.

사례는 성공과 한계를 함께 보존한다. [정상 요청 해소](figures/Dev_QA_normal_review_removed.png) · [근거리 FP 회수](figures/Dev_QA_near_FP_recalled.png) · [차선 출력이 거의 없는 FN](figures/Dev_QA_near_FN_sparse_prediction.png) · [남은 대리 FN 미회수](figures/Dev_QA_remaining_missed_proxy.png). 마지막 사례의 희미한 차선은 사람 가시성 정답이 없어 물리적 실패로 단정할 수 없다. [사례 원장](Dev_QA_cases.json)과 [Cal 군집 원장](Cal_gallery.json)에 실제 RGB/GT/추론 입력 해시를 남겼다.

[ROS HUD](figures/HUD_ROS_replay_recording.jpg)는 별도 ROS master에서 열린 Dev RGB를 재생한 기능 시험이다. 시뮬레이터 카메라 직접 입력·사람 휠 주행·새 환경 정확도 시험을 대신하지 않는다. 전체 원본/배치/학습 로그는 로컬 실험 볼륨에 보존하며 팀 저장소에는 집계와 검증한 그림만 둔다.
