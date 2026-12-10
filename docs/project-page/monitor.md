# CURVE 모니터 읽는 법

12월 8일 온라인 기본 설정은 GP가 고른 데이터로 세 차례 누적 재학습한 차선 인지모델과, 그 가중치의 출력으로 다시 적합·보정한 통합 28열 GP를 사용한다. 화면과 녹화기는 같은 GP의 결과를 사용한다.

공개 영상은 MORAI의 직선 다차로 구간 88.8 m를 달리면서 맑은 13시 → 눈 오는 05시 → 맑은 13시로 전환한 실제 시뮬레이터 주행이다. 카메라 원본을 GPU 추론 서비스와 이벤트 녹화기에 연결했다. 8.3초에 추정 IoU가 0.505이고 최근 검수 점수가 연속 0.771·0.875로 진입 임계 0.6995를 넘겨 녹화를 시작했다. 33.4초에 클립이 닫혔다. 원본 JPEG 79장의 해시와 바이트 수를 저장 기록에 대조했고 대기 중 기록은 0장이었다. [공개 시연](../../sites/curve/dist/assets/monitor/straight-drive-review.mp4) · [원본 영상](../../sites/curve/dist/assets/monitor/straight-drive.mp4) · [촬영·검증 기록](../../sites/curve/dist/assets/monitor/straight-drive.json)

[현재 실행 설정](../../models/online/current.json) · [녹화 정책](../../models/review/gp-cumulative-joint28-20261208/recording_policy.json) · [별도 ROS 재생 검증](../../models/review/gp-cumulative-joint28-20261208/ros_replay.json) · [온라인 실행 안내](../guides/온라인_녹화_실행.md)

## 현재 모니터 화면

| 화면 | 읽는 방법 |
| --- | --- |
| Front camera / prediction | 카메라 원본과 검은 배경의 독립 추론 창이다. 흰색·노란색은 차선, 붉은색은 정지선 예측이다. 표시 클래스가 하나도 없으면 문구가 뜬다. ROS 실시간 카메라 모드에서는 작은 창과 점수가 마지막 추론 프레임을 가리킨다. 이번 영상은 원본과 마스크가 같은 프레임인 모드다. |
| Estimated lane IoU | 흰색·노란색 차선의 예측과 정답이 얼마나 겹칠지 GP가 0–1로 추정한다. 실제 IoU는 정답을 확보한 뒤 계산한다. |
| GP latent SD | 현재 28열 GP가 추정한 잠재 IoU의 표준편차다. 값이 클수록 해당 프레임의 추정 평균에 불확실성이 크다. 단위는 IoU다. |
| Review below / Appearance | 카메라 밝기·대비·색 등 외관을 기준으로 임계를 정한다. 어두운 그룹 0·1은 0.50, 중간 그룹 2와 밝은 그룹 3·4는 0.70이다. 해당 중심까지 거리가 학습 분포의 99분위수를 넘으면 ‘Outside reference range’(OOD)를 표시하고 0.60을 사용한다. 기상이나 실제 시각을 입력하지 않는다. |
| Candidate for review | 추정 IoU가 현재 임계 **미만**이면 후보가 된다. 최종 편입은 이후 회차 예산 안에서 우선순위로 정한다. |
| Review priority | GP가 예측한 근거리·원거리 차선 오류와 상부·보닛 오검출에 각각 1·0.25·0.5를 곱해 더한다. 이 값이 보정 프레임 중 어디쯤인지 0–100의 백분위로 표시한다. 90점이면 보정 프레임의 약 90%보다 우선순위가 높다는 뜻이다. 오류 확률과는 단위가 다르다. |
| Predicted error scores | 가중합에 들어가는 각 영역의 GP 평균 예측값이다. 근·원거리는 누락과 오검출을 포함하고, 상부·보닛은 오검출만 센다. 회귀 출력이라 일부 프레임에서 0–1 밖의 값도 가능하다. |
| Event recorder / Recorder score / Entry | 현행 검수 점수가 0.6995 이상인 신선한 추론이 연속 두 번 들어오면 녹화 진입 조건을 충족한다. Buffering은 직전 RGB를 메모리에 보관하는 상태, Saving event clip은 실제 저장, Saving post-event context는 사건 뒤 장면을 덧붙이는 상태다. 저장 공간 부족이나 오류는 여기에 표시한다. |

## 이전 화면의 진단 항목

| 항목 | 뜻과 현재 위치 |
| --- | --- |
| 90% interval / GP predictive SD | r4 품질 추정의 보정 구간과 예측 표준편차다. 통합 28열 화면은 확정된 평균 기반 선별 정책을 사용한다. r4 구간은 녹화기 상태 기록에서 확인한다. |
| GT exploration / Information (nats) / Pending GT anchors | 추가 라벨을 얻을 잠재적 정보량과 이미 검수를 의뢰한 가상 관측 지점 수다. 기본 설정에서는 별도 GT 탐색 녹화가 꺼져 있다. 공인된 오류나 이미 얻은 라벨의 수를 뜻하지 않는다. 활성화한 탐색 녹화는 상태 줄에 표시한다. |
| Inferred weather / lighting / cluster | 구형 r4가 RGB에서 추정한 환경이다. 새 화면에는 실제 28열 정책의 임계를 결정하는 외관 그룹을 표시한다. |
| Hz / scored RGB age / RX→GP P95 | 초당 추론 건수, 마지막 추론 입력의 경과 시간, 수신부터 추론 수락까지 지연의 95분위수다. 운영 점검은 모니터의 `/state`에서 한다. 2초가 지난 추론의 마스크와 품질 점수는 화면에서 숨긴다. |
| Clips / Review / GT audit / Idle RGB saved | 저장 클립 수, 검수 요청 수, 별도 탐색 요청 수, 대기 중 디스크에 쓴 RGB 파일 수다. 요청과 저장은 각각 집계되며 `/state`에서 확인한다. 대기와 저장의 실제 전환은 영상 하단에서 확인한다. |

## 기존 공개 영상의 재현 범위

영상 촬영 당시 모니터는 1회차 지리 분할 다섯 개 중 **분할 0**의 고정 GP, 같은 분할의 보정 프레임 1,568장과 외관 중심을 사용한다. 데모용 분할은 영상을 보기 전에 선택했다. 1회차 전체 지표는 각 도로의 보류 분할에서 계산한다. 현재 배포용 추정기의 학습·보정 내역은 [누적 3회차 GP 기록](../../models/review/gp-cumulative-joint28-20261208/adoption.json)에 있다.

당시 분할 0의 보류 프레임 4,087장에서 화면용 GP의 예상 IoU·검수 백분위·외관 그룹을 대조했다. 실제 RGB 9장도 JPEG90부터 다시 실행해 같은 그룹과 백분위, 최대 0.00000006 미만의 IoU 차이를 확인했다. 영상에서 39.3초의 검수 후보 표시는 화면용 GP에서, 45초의 저장 시작은 별도 r4 녹화기에서 나왔다.

[영상 촬영 당시 화면용 GP](../../models/review/curve-joint28/primary/display.json) · [당시 r4 녹화기](../../models/online/gp-downstream-20261202.json) · [촬영 및 프레임 증빙](../../sites/curve/dist/assets/monitor/joint28-pid.json)
