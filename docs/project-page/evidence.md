# CURVE 페이지에 사용할 근거

[최종 발표의 주장과 한계](final-presentation.md) · [교정 GT 실험·가중치](../experiments/controlled-202612/README.md) · [동결한 GP의 새 세션 추정 오차](https://ahnsh03.github.io/2026-2-ML/#quality)

[페이지 준비 시작점](README.md) · [팀 실험 목차](../experiments/README.md)

## 발표 수치의 근거 · 12월 8일 교정 GT 독립·누적 실험

| 질문 | 같은 조건에서 관측한 값 | 다운로드 |
|---|---|---|
| 같은 수를 검수하면 오류가 얼마나 나오나? | 12,288장씩 검수해 무작위 4,827장, OLS 11,903장, RF 11,957장, GP 11,907장. 세 후보 풀에서 확인한 중요 오류는 23,803장이다. | [회차별 분자와 분모](../../sites/curve/dist/results/independent/selection.csv) |
| 그 장면으로 학습하면 다른 도로에서도 좋아지나? | 최종 2,160장 432셀의 세 회차 평균 IoU는 무작위 64.82%, OLS 66.94%, RF 67.07%, GP 66.93%다. 모든 독립 학습이 같은 m-v6에서 출발했다. | [체크포인트와 두 학습 시점](../../sites/curve/dist/results/independent/perception.csv) · [18,000스텝 집계](../../sites/curve/dist/results/independent/summary.csv) |
| 정답 없이 인지 품질을 가늠할 수 있나? | 회차별 GP 추정 IoU MAE 0.0759 / 0.0625 / 0.0622. 같은 입력의 세 추정기 가운데 매번 가장 작았다. | [선별기 지표](../../sites/curve/dist/results/independent/selection.csv) |
| 비용 절감과 누적 개선은 어디까지 측정했나? | 신규 검수 장수를 고정했다. 인력·소요시간·금전 비용은 측정하지 않았다. 누적 1단계는 독립 1회차와 공유한다. 최종 12,288장 단계의 공통 시험 IoU는 무작위 68.64%, OLS 68.66%, RF 68.36%, GP 69.09%다. | [공개 단계별 자료](../../sites/curve/dist/results/independent/cumulative.csv) |

현재 발표에 쓸 수치와 영어 문장은 [팀 발표 요약](independent-study.md)에 있다. 팀 작업 디렉터리의 `outputs/three_round_corrected_20261207/results/release.json`과 완료 표식으로 원장을 확인했다. 공개 CSV와 실험 정의의 SHA-256은 [출처 색인](../../sites/curve/dist/results/independent/study.json)에 있다. 12월 5일 원 라벨 1회차와 12월 2일 r3/r4 실험은 당시 방법·영상과 비교 조건을 추적하는 역사 자료다.

방법 절과 발표 첫 두 장의 사진은 교정된 독립 2회차 GP 검수 목록의 맑은 06시 프레임이다. 도로는 `A2256W000250`, RGB ID는 `b003c5373d2ad0742778acc430f1d8d5608bc1054125f3e7042417dce33498eb`이다. m-v6는 보닛의 반사를 차선으로 표시했다. 공개 EMA 가중치로 CPU 추론을 재생해 전체 640×360 격자의 교집합 168픽셀, 오검출 1,292픽셀, 누락 1,769픽셀이 저장 원장과 같은지 확인했다. 당시 GP 추정값은 0.122311, 실측은 168 / (168 + 1,292 + 1,769) = 0.052028이었다. 화면 확대는 세 이미지에 같은 범위로 적용된다. 이 사례는 오류의 모양을 설명하기 위해 골랐다. [RGB·표적·선별 목록 해시](../../sites/curve/dist/results/independent/study.json) · [추론 마스크](../../sites/curve/dist/assets/hood-reflection/prediction-mask.png) · [참조 마스크](../../sites/curve/dist/assets/hood-reflection/reference-mask.png)

## 첫 화면의 13시 비교 장면

12월 5일 파일럿 후보 20,480장의 추론 기록에서 시각을 13시로 맞추고, 날씨와 장소를 비교하기 좋은 세 장면을 사후에 골랐다. 두 진입로 장면의 촬영 위치는 같은 도로 링크에서 약 1.3m 떨어져 있다. IoU는 아래 세 프레임에서 흰색·노란색 차선 픽셀의 교집합을 합집합으로 나눈 값이다. 환경별 종합 평가는 별도 데이터셋에서 진행한다.

| 장면 | 시뮬레이터 도로 링크 | RGB 원본 SHA-256 (파일럿 샘플 ID) | TP / FP / FN | 프레임 IoU |
|---|---|---|---|---|
| 맑은 교차로 | `A2256W000222` | `1d4af170fbc6487c494c0c09da4cb86f6d3c3e626ef50baaf4d5844e87da48ee` | 210 / 1051 / 426 | 0.12448 |
| 맑은 진입로 | `A2256W000446` | `46af6afa8ebf371a387deb54d8d0ea574a7ebc53fd92b6f73afd730df7e75a60` | 3175 / 50 / 188 | 0.93027 |
| 폭풍우가 내리는 진입로 | `A2256W000446` | `1bbaacef0fd3654f332caf6969cd5d39396e170ee86b46477df0914cbe1e0c8b` | 3130 / 90 / 317 | 0.88493 |

교차로의 세 번째 열은 원 시뮬레이터 라벨과 팀 검수본을 전환한다. 같은 RGB 해시의 표본에서 시뮬레이터는 전방 유도 점선을 정지선으로 분류했다. 팀은 이 프레임의 점선 10개를 흰 차선으로 수정했고 가로 정지선은 보존했다. 팀 작업 디렉터리의 `outputs/junction_dash_audit_20261207/reviewed_gt/manifest.json`과 `road_marking/nov23_g1mixed_b_000073.png`가 출처다. 검수 마스크의 SHA-256은 `4fcb6e0a29890910e4fa834849b0eec27323fa58400f5e700fae1caebbef4306`이다. 같은 m-v6 예측을 사용하고 마스크만 최근접 보간으로 640×360으로 맞추면 TP/FP/FN은 1,216/45/596, **IoU는 0.65482**다. 첫 표의 0.12448은 원 라벨로 계산한 값이다. [공개 검수 오버레이](../../sites/curve/dist/assets/sunny-junction/reviewed-lanes.png)는 해당 점선을 검수한 범위만 보여준다. 현재 독립 12건의 선별 표적·재학습 마스크는 교정 GT 릴리스에 연결된다. 교정 전 12월 5일 파일럿 집계는 당시 원 라벨을 사용했다.

세 번째 장면을 고를 때는 같은 도로 링크와 13시 조건에서 맑은 기준 장면과 평면 좌표가 가장 가까운 프레임을 날씨별로 비교했다. 기존 안개 장면은 0.92524, 비는 0.91460, 눈은 0.89536이었다. 폭풍우 장면에서는 어두워진 노면과 가까운 차선의 예측을 함께 확인할 수 있다.

팀 작업 디렉터리의 `outputs/pilot_20480_20261205/revalidation/cache_index.json`에서 샘플 ID로 RGB와 Semantic 원본을 찾는다. [기본 m-v6 EMA](../baselines/medium_v6_baseline_evidence.json)의 체크포인트로 [JPEG 품질 90 입력](../../src/quality_estimation/native.py)을 다시 추론하고, 640×384 출력의 위아래 12픽셀 패딩을 제외했다. 추론과 시뮬레이터 정답에서 클래스 1·2를 합쳤으며 각 프레임의 TP, FP, FN과 입력 픽셀 해시가 보관된 `features/shard_*.npz` 기록과 일치한다. 공개 그림은 640×360으로 줄인 원본 RGB 위에 두 마스크를 같은 색으로 합성했다.

## 검수 챌린지와 연구 결과에 쓸 기존 자료

| 자료 | 사용할 수 있는 범위 |
|---|---|
| [프레임 색인](../baselines/downstream_validation_20261202/frame_index.json)과 [이미지 원본](../baselines/downstream_validation_20261202/frames/) | 같은 지점에서 6개 날씨 × 2개 시각에 고정한 12장이다. 각 항목의 `files`에서 RGB, 차선 GT 마스크, r3/r4 예측 마스크 및 오버레이 경로를 얻는다. 장면별 IoU와 해시도 있다. 이 파일은 표시용이며 주행 동영상이나 학습 후보에서 실제 선별된 12장의 표본으로 해석할 수 없다. |
| [통합 28열 모니터 영상](../../sites/curve/dist/assets/monitor/joint28-pid.mp4) · [촬영 기록](../../sites/curve/dist/assets/monitor/joint28-pid.json) | 원본 m-v6 마스크, 분할 0의 통합 GP28, 같은 프레임의 r4 녹화기를 주행 중 함께 실행했다. 39.3초에 검수 후보, 45초에 실제 녹화, 56.2초에 메모리 대기로 돌아온다. [표시 항목 해설](monitor.md) |
| [이전 r4 전용 영상](../../sites/curve/dist/assets/monitor/online-pid.mp4) · [촬영 및 검증 기록](../../sites/curve/dist/assets/monitor/online-pid.json) | 새 PID 주행 중 전방 RGB가 도착할 때마다 r4 인지 모델과 품질·검수 GP를 실행하고 같은 프레임 위에 마스크를 그린 실제 HUD다. 33.5초 예상 IoU 0.830, 40초 0.423이고 검수 점수 0.962로 실제 클립 저장을 시작했다. 51.2초에 모니터링으로 복귀한다. 이 IoU는 GT 대조 점수가 아니다. |
| [PID 주행 영상과 촬영 기록](../../sites/curve/dist/assets/recorder/pid-drive.json) | `A2256W000334`에서 같은 차량이 맑은 13시 → 비 오는 13시 → 비 오는 18시 순으로 달린 60초다. 거리·속도는 차량 텔레메트리, 기상 전환은 제어 요청과 확인 응답 시각, 녹색 차선은 촬영 후 동일한 전방 RGB에 적용한 m-v6 EMA에서 얻었다. 공개 기록에는 체크포인트·원본 프레임·마스크 해시가 있다. |
| [r4 ROS 시연 자료](../baselines/downstream_validation_20261202/videos/)와 [이전 영상 색인](../baselines/downstream_validation_20261202/existing_media_index.json) | r4 60초 영상은 정차 상태에서 환경을 바꿔 기록 상태 전이를 확인한 자료다. 이전 연속 주행 영상은 별도 r3 기록이다. 두 이전 영상은 같은 경로의 전후 비교 쌍으로 편집할 수 없다. |
| [12월 2일 실험 인계](../baselines/downstream_validation_20261202/PROJECT_PAGE_HANDOFF.md) · [초기 모델의 희소 환경 실험](../baselines/early_stage_selection_20261202/PROJECT_PAGE_HANDOFF.md) | 수치·그림·기존 영어 설명의 출처다. 희소 환경 실험은 별도 후보 풀과 모델을 사용했다. 새 결과가 들어오면 회차와 비교 대상을 명시해 추가한다. |
