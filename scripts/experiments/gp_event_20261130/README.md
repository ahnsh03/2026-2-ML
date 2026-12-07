# GP 기본 검수·event-only 온라인 실험

이 작업은 이전 confirmation 1,152장을 사용자 요청에 따라 **최신 Dev로 재분류**한다. 새 확인 자료를 수집하기 전에 인지 체크포인트·GP·Cal 정책·평가 기준을 동결한다. 이전 독립 확인을 다시 독립 결과라고 부르지 않는다.

1. `threshold_study.py`: 동일한 최신 Dev/선별 예산에서 GP·고정 IoU·환경 상대 기준을 비교한다.
2. `acquisition_study.py`: 품질 GP의 조건부 정보량으로 GT를 확보하는 소규모 오프라인 실험이다. 탐색은 실패 판정과 구분한다.
3. `select_gp_training_bank.py`: GT 수치를 읽지 않는 GP 선별을 먼저 봉인한 다음 별도로 GT를 연결한다. GT 환경 선별은 별도의 oracle 개입으로 표시한다.
4. `materialize_milestone.py`와 `choose_latest_perception.py`: 사전 지정 snapshot을 최신 Dev와 기존 보존 자료로 고른다. 완료한 전체 실행과 선택한 가중치의 학습 step·실제 표본 노출을 구분한다.
5. `refit_selected_review.py`: 선택한 인지 버전으로 X/y를 다시 생성한다. Q 학습 레시피49열과 검수49/69열을 GP·RF에서 비교하며, 같은 Dev의 오류·근거리 회수 차이가 충분히 작으면 작은 검수 입력을 고른다. RGB 환경 모델은 검증한 바이트를 재사용한다.
6. `freeze_confirmation.py` → 별도의 실제 수집 → `assess_review.py`: 모델·정책을 먼저 동결하고, RGB 선별을 봉인한 뒤 GT를 평가한다. 새 확인 자료로 다른 checkpoint나 RF를 사후 채택하지 않는다.
7. `replay_event_anchors.py`: 실제 기록된 trigger anchor의 원본 JPEG·특징·GP 예측·계획된 GT 표본 공분산을 재생한다. 평상시 RGB는 저장하지 않으므로 전체 프레임 재현이라고 주장하지 않는다.
8. `report.py`: 동결된 수치에서 인지 gate와 게시 결정을 다시 확인하고, 개인 경로·선택 표본 ID를 제외한 영문 집계 보고서를 만든다. 원본 입력 해시와 공개 파일 해시를 별도로 남긴다.
9. `make_figures.py`와 `make_cases.py`: 같은 결과의 영문 그림과 실제 RGB/GT/부모·자식 예측 사례를 생성한다. GT 사례는 정량 평가의 픽셀·카운트와 대조하며 시연 이미지나 가짜 GT로 대체하지 않는다.
10. `record_debug_video.py`: 명시적으로 시연 HUD를 녹화한다. 벽시계 타임스탬프·실제 영상 길이·FFmpeg 신원을 검수한다. 이 발표용 영상과 event-only 원본 데이터 수집은 별개다.
11. `export_gt_exploration_queue.py`: 이미 저장한 trigger anchor의 모델 신원·JPEG·품질 벡터를 확인하고, 같은 GP의 조건부 공분산으로 GT 우선 확인 목록을 만든다. 새 GT 관측·RGB 녹화·평균 갱신은 하지 않는다.
12. `diagnose_review_targets.py`: fit/Dev/Cal/새 확인 팩의 지원 FP/FN 정답 분포를 집계한다. 새 확인에서 원거리 오류가 포화한 사실을 숨기거나 새 임계 적합에 이용하지 않는다.
13. `assess_replay_control.py`와 `plot_full_replay_control.py`: 별도 등록한 동일 예산 replay-only 보조 대조를 집계·그림으로 만든다. primary 채택 결과를 바꾸지 않는다.
14. `plot_gt_planning.py`: 실제 GP의 후보 공분산과 가상 GT 확보 후 잠재분산을 그린다. 실제 라벨 효율이나 정확도 향상 그림이 아니다.

학습은 `quality_estimation.retrain_streaming`, 실시간 수동 주행은 `roslaunch ml_quality_monitor online.launch`를 사용한다. 실제 장비의 데이터 경로는 로컬 환경파일과 실험 원장에 둔다. 기본 런치는 오류 검수 구간만 녹화한다. GT 탐색 녹화는 `enable_gt_audit:=true`로 별도 활성화하며, 불확실성이 높다는 이유로 실패라고 부르지 않는다.

`smooth_demo_drive.py`는 별도의 저속 연구용 제어기다. 수동 주행 런치에서 실행되지 않는다. 연결된 한 경로를 연속 주행하며 속도·조향 변화율을 제한하고, watchdog·경로 이탈·진행 정지 기준으로 중단한다. SDK/UDP 제어기와 ROS 관찰기의 제어 권한을 섞지 않는다.

## 연속 주행 재생

Windows에서 [UDP 릴레이](../roi9_drive_20261126/windows_udp_relay.ps1)를 `-Root`로 지정한 새 실험 디렉터리에 실행한다. 시뮬레이터는 P단 정차 상태에서 시작한다. SDK 환경에서 팀 레포 루트를 기준으로 다음 명령을 실행한다. `PLAN`은 `points`(지도 좌표의 순서 있는 배열)와 `start_pose`(location·rotation)를 가진 주행 계획이고 `RELAY`는 Windows와 공유하는 릴레이 경로다. `OUT`은 새 결과 경로다.

```bash
PYTHONPATH="src:${PYTHONPATH}" python scripts/experiments/gp_event_20261130/smooth_demo_drive.py \
  --plan "$PLAN" --udp-relay "$RELAY" --output "$OUT" --endpoint "$MORAI_ENDPOINT" \
  --hard-stop-utc "$(date -u -d '+5 minutes' '+%FT%T+00:00')"
```

시연과 네 채널 GT 수집의 기본 순항 목표는 20km/h다. 곡률과 남은 경로에 따라 감속한다. `--target-kph`로 더 낮은 목표를 지정할 수 있다. 원격 상태 수신이 끊기거나 경로를 벗어나면 중단한다. 주행 중 `$OUT/STOP` 파일로 시연을 종료할 수 있다. 실측 전륜 조향각은 `control.jsonl`의 `actual_steering_deg`에 기록한다. 릴레이 종료는 공유 디렉터리에 `STOP` 파일을 만드는 방식이다. 릴레이가 마지막 P단 패킷을 보낸 뒤 키보드 모드를 확인한다.
