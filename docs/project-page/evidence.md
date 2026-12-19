# CURVE 페이지에 사용할 근거

[최종 발표의 주장과 한계](final-presentation.md) · [교정 GT 실험·가중치](../experiments/controlled-202612/README.md) · [동결한 GP의 새 세션 추정 오차](https://ahnsh03.github.io/2026-2-CURVE/paper/#quality)

[페이지 준비 시작점](README.md) · [팀 실험 목차](../experiments/README.md)

## 품질 추정과 검수 정밀도 그림

- 차선 IoU 추정 MAE는 새 주행 두 묶음 40,937프레임에서 **GP 0.0623**, RF 0.0707, OLS 0.0875였다. [새 주행 합산 원표](../../sites/curve/dist/results/independent/quality-diagnostics.csv)
- 정밀도 그림에는 **m-v6 후보 61,417장, 방식별 검수 12,288장**을 표기한다. 무작위 4,827장과 GP 11,907장의 원집계 비율이 성과발표회 대표값 2.47배다. 검수 100장당 실제 오류는 반올림해 무작위 39장, GP 97장이다. [포스터용 원본 그림](../../sites/curve/dist/results/independent/review-yield.svg) · [원수치와 데이터셋별 요약](../experiments/study-index/README.md)

## Paper 대표 결과 · 15,000장 × 3묶음, 30 m 평가

- **검수.** B0와 GP를 고정해 후보 45,000장 중 방식별 9,000장을 검수했다. 실제 오류 9,680장 중 GP는 5,348장, 무작위는 1,944장을 찾아 같은 검수량에서 **2.75배**였다. 정밀도는 59.42%와 21.60%, 회수율은 55.25%와 20.08%다. [독립 선별 원장](../../sites/curve/dist/results/range30/independent_selection.csv)
- **누적 재학습.** 각 방식이 직전 모델을 이어 받은 R3에서 고정 시험 2,160장의 18환경 평균 IoU는 GP 65.26%, 무작위 62.77%다. 초기 IoU 순서를 고정하면 포스터·A6의 하위 4환경은 GP 53.01%, 무작위 47.81%로 +5.20%p이고, 12쪽의 하위 6환경은 55.42%와 50.10%로 +5.32%p다. 각 모델에서 다시 순위를 매긴 연구용 하위 4환경 평균의 차이는 +5.12%p다. 차이는 반올림 전 원점수로 계산한다. 날씨별 히트맵의 한 칸은 같은 날씨·시간대에서 GP3와 RD3의 차이다. [모델별 점수](../../sites/curve/dist/results/range30/fixed_test_models.csv) · [18개 환경별 점수](../../sites/curve/dist/results/range30/fixed_test_18_environments.csv)

## 이전 네 방식 비교 · 12월 8일 교정 GT 독립·누적 실험

| 질문 | 같은 조건에서 관측한 값 | 다운로드 |
|---|---|---|
| 같은 수를 검수하면 오류가 얼마나 나오나? | 12,288장씩 검수해 무작위 4,827장, OLS 11,903장, RF 11,957장, GP 11,907장. 세 후보 풀에서 확인한 중요 오류는 23,803장이다. | [회차별 분자와 분모](../../sites/curve/dist/results/independent/selection.csv) |
| 그 장면으로 학습하면 다른 도로에서도 좋아지나? | 최종 2,160장 432셀의 세 회차 평균 IoU는 무작위 64.82%, OLS 66.94%, RF 67.07%, GP 66.93%다. 모든 독립 학습이 같은 m-v6에서 출발했다. | [체크포인트와 두 학습 시점](../../sites/curve/dist/results/independent/perception.csv) · [18,000스텝 집계](../../sites/curve/dist/results/independent/summary.csv) |
| 정답 없이 인지 품질을 가늠할 수 있나? | 회차별 GP 추정 IoU MAE 0.0759 / 0.0625 / 0.0622. 같은 입력의 세 추정기 가운데 매번 가장 작았다. | [선별기 지표](../../sites/curve/dist/results/independent/selection.csv) |
| 비용 절감과 누적 개선은 어디까지 측정했나? | 신규 검수 장수를 고정했다. 인력·소요시간·금전 비용은 측정하지 않았다. 누적 1단계는 독립 1회차와 공유한다. 최종 12,288장 단계의 공통 시험 IoU는 무작위 68.64%, OLS 68.66%, RF 68.36%, GP 69.09%다. | [공개 단계별 자료](../../sites/curve/dist/results/independent/cumulative.csv) |

성과발표회에는 [포스터·5분 발표 작성 지침](README.md#성과발표회-포스터와-5분-발표)을 적용한다. 기존 연구 발표의 수치와 영어 문장은 [팀 발표 요약](independent-study.md)에 있다. 팀 작업 디렉터리의 `outputs/three_round_corrected_20261207/results/release.json`과 완료 표식으로 원장을 확인했다. 공개 CSV와 실험 정의의 SHA-256은 [출처 색인](../../sites/curve/dist/results/independent/study.json)에 있다. 12월 5일 원 라벨 1회차와 12월 2일 r3/r4 실험은 당시 방법·영상과 비교 조건을 추적하는 역사 자료다.

Paper의 보닛 반사 사례와 기존 8분 연구 발표 첫 두 장의 사진은 교정된 독립 2회차 GP 검수 목록의 맑은 06시 프레임이다. 도로는 `A2256W000250`, RGB ID는 `b003c5373d2ad0742778acc430f1d8d5608bc1054125f3e7042417dce33498eb`이다. m-v6는 보닛의 반사를 차선으로 표시했다. 공개 EMA 가중치로 CPU 추론을 재생해 전체 640×360 격자의 교집합 168픽셀, 오검출 1,292픽셀, 누락 1,769픽셀이 저장 원장과 같은지 확인했다. 당시 GP 추정값은 0.122311, 실측은 168 / (168 + 1,292 + 1,769) = 0.052028이었다. 화면 확대는 세 이미지에 같은 범위로 적용된다. 이 사례는 오류의 모양을 설명하기 위해 골랐다. [RGB·표적·선별 목록 해시](../../sites/curve/dist/results/independent/study.json) · [추론 마스크](../../sites/curve/dist/assets/hood-reflection/prediction-mask.png) · [참조 마스크](../../sites/curve/dist/assets/hood-reflection/reference-mask.png)

## RD20 첫 회차의 희소 오류 선별 재현 · 12월 9일

주간 16,384장·박명 2,048장·야간 2,048장으로 만든 RD20의 원래 후보와 1회차 무작위 목록을 해시로 확인했다. 후보는 앞선 개발 묶음 6,811장과 다음 두 묶음 6,845장·6,824장으로 구성된다. 같은 m-v6가 낸 예측에 당시 GP의 28열 특징, 환경별 IoU 기준, 검수 점수와 순위 규칙을 그대로 적용했다. GP와 무작위가 각각 4,096장을 확정한 뒤 교정 GT를 연결했다. 전체 중요 오류 3,547장 중 GP가 2,856장, 무작위가 695장을 회수했다. 이에 따른 검수 정밀도는 69.7%와 17.0%, 후보 오류의 회수율은 80.5%와 19.6%다. 이 결과는 초기 인지모델의 첫 선별에 해당한다. RD20의 누적 시험 IoU는 기존 무작위 학습에서 측정한 값이다. [선별 결과와 목록 해시](../../sites/curve/dist/results/rd20-selection-replay.json) · [기존 후보 구성](../experiments/controlled-202612/rd20-pool-lock.json)

재현하려면 독립 실험 릴리스의 `independent-protocol.zip`과 `independent-evidence.zip`을 같은 디렉터리에 놓고 팀 저장소 루트에서 아래 명령을 실행한다. 결과 디렉터리에 두 선별 목록과 집계가 생성된다. [공개 실험 자료](https://github.com/ahnsh03/2026-2-CURVE/releases/tag/curve-independent-20261208) · [재현 코드](../../scripts/experiments/curve_release/replay_rd20_selection.py)

```bash
PYTHONPATH=src python scripts/experiments/curve_release/replay_rd20_selection.py RELEASE_DIR OUTPUT_DIR
```

## 무엇을 보면 정답 없이 차선 IoU를 추정할 수 있나?

보닛에 밝은 줄이 있다는 단서는 카메라에서 얻고, 차선으로 예측한 면적과 그 예측의 불확실성은 인지모델 출력에서 얻는다. 두 종류의 단서를 구분해 시험한 11월 24일 실험은 동일한 m-v6 예측을 사용했다. 6개 지리 구역의 1,728장으로 입력 구성별 GP를 학습하고, 같은 4가지 GP 설정을 공간 교차검증으로 비교한 뒤 별도 2개 구역 576장에서 흰색·노란색 차선 합집합 IoU의 평균 절대 추정 오차를 측정했다.

| GP에 제공한 정보 | 특징 수 | 개발 576장 IoU MAE |
|---|---:|---:|
| 영상의 색·밝기·질감 등 | 180 | 0.0892 |
| 인지모델의 영역·확률 출력 | 80 | 0.0649 |
| 두 묶음의 합집합 | 260 | 0.0629 |

영상만 쓸 때와 비교하면 인지 출력을 함께 쓸 때 오차가 0.0263 작았다. 출력만 쓸 때에 영상 특징을 더한 차이는 0.0020이었다. 차이는 같은 576장에서 해당 GP 구성끼리 관측한 값이다. [입력 구성 정의](../../src/quality_estimation/region_feature_views.py) · [학습·평가 조건](../baselines/roi9_features_20261124/protocols/protocol.json) · [구성별 원수치](../baselines/roi9_features_20261124/development_comparisons.json)

최종 28개는 영상 특징 10개, 인지 출력의 면적·확률 통계 14개, 픽셀 불확실성 1개, 근거리와 원거리의 출력 차이 3개다. 별도의 교정 전 20,480장 개발 비교에서 동일한 분할·학습 ID·GP 절차를 썼을 때 통합 28·49·69열의 MAE는 각각 0.08365·0.08639·0.08517이었다. 이후 교정 GT로 동결 추정기를 평가한 새 주행 40,937장의 MAE 0.0623은 최종 시스템의 성적이다. 특징 선택에 따른 효과 크기는 같은 자료 안에서 비교한다. [28개 특징의 선정 과정](../experiments/ROI9_GP와_26R1_검증_20261126.md) · [특징 목록과 폭 비교 원장](../../scripts/experiments/curve_feature_width_20261207/)

<a id="첫-화면의-세-가지-검수-결정"></a>

## 신규 장면 선별과 기존 라벨 검수

모든 사례는 원본 m-v6의 흰색·노란색 차선 예측이다. RGB와 추론만으로 매긴 점수와 라벨을 연 뒤에 확인한 값을 구분한다. 교차로는 기존 라벨을 다시 검토한 사례이고, 첫 화면의 여섯 장면은 실제 회차별 GP 검수 목록과 교정 GT를 대조했다. 각 장면은 선별 결과를 설명하는 예시이며, 초록의 오류 비율은 세 묶음의 전체 후보에서 집계했다. [프레임 ID·모델 점수·선택 여부](../../sites/curve/dist/results/independent/scene-decisions.json)

| 검수 결정 | 장면 | GP 예상 IoU | 주어진 라벨로 측정한 IoU |
|---|---|---:|---|
| 기존 라벨 수정 | 13시 맑은 교차로, `A2256W000222` | 0.503 | 원본 0.124 → 검수본 0.655 |
| 신규 라벨 우선 배정 | 06시 맑은 굽은 도로, `A2256W000250` | 0.122 | 0.052. 2회차 GP가 4,096장 안에 선별 |
| 이번 검수에서 보류 | 13시 폭풍우 진입로, `A2256W000446` | 0.823 | 0.885. 1회차 GP 목록 밖 |
| 이번 검수에서 보류 | 13시 눈 내리는 진입로, `A2256W000446` | 0.820 | 0.895. 1회차 GP 목록 밖 |
| 근거리 누락 선별 | 06시 흐린 새벽, `A2256W000444` | 0.114 | 0.031. 2회차 GP 목록 안 |
| 이번 검수에서 보류 | 17시 흐린 해질녘, `A2256W000320` | 0.717 | 0.706. 1회차 GP 목록 밖. 근거리 누락·오검출 등 중요 오류 없음 |
| 근거리 누락·오검출 선별 | 10시 폭풍우 속 고가도로, `A2256W001164` | 0.318 | 0.323. 2회차 GP 목록 안 |

**교차로 검수의 재현.** 교정 전 파일럿의 `joint28_quality`와 원래 픽셀 집계로 20,480장의 차이를 다시 계산했다. 교차로는 추정 0.50345, 원 GT 실측 0.12448이었다. 추정값이 실측을 웃돈 순서로는 151번째, 차이의 절댓값으로는 185번째다. 리뷰어가 원 라벨의 정지선 분류를 확인하고 유도 점선 10개를 차선으로 바꿨다. 같은 예측에서 TP/FP/FN은 210/1,051/426에서 1,216/45/596으로 바뀌어 IoU가 0.65482가 됐다. 검수 마스크 해시는 `4fcb6e0a29890910e4fa834849b0eec27323fa58400f5e700fae1caebbef4306`이다. [교정 전 점수·픽셀 원장](https://github.com/ahnsh03/2026-2-CURVE/releases/tag/curve-feature-development-20261205) · [검수 오버레이](../../sites/curve/dist/assets/sunny-junction/reviewed-lanes.png)

**기존 라벨의 오프라인 우선순위.** 추정값에서 원 GT 실측을 뺀 값이 큰 순으로 4,096장을 골라 전수검사 결과와 사후 대조하면 확정 교정 1,988장 중 638장이 포함된다. 원 실측 IoU가 낮은 순으로 같은 수를 고르면 549장이다. 이 결과는 시뮬레이터의 특정 점선 오류를 대상으로 한다. 사람이 붙인 라벨의 일관성을 검토할 때에도 후보를 정렬할 수 있고 실제 오류 여부는 검수자가 판단한다. [원래 검수 조건·대조군](../experiments/비교차로_환경임계_회차평가_20261205.md#12월-7일-교차로-점선-gt-교정과-오프라인-라벨-검수)

**신규 영상의 우선순위.** Motivation의 여섯 장면은 교정 독립 실험의 `scores.npz`·`corrected_targets.npz`·`GP.json`에서 RGB ID를 맞췄다. 원본 m-v6와 같은 640×360 격자에서 공개 오버레이의 픽셀을 대조했다. 폭풍우 진입로의 TP/FP/FN은 3,130/90/317이고 흐린 해질녘은 1,121/64/403이다. 두 흐린 장면은 도로와 시각이 달라 같은 날씨에서 검수 판단이 달라지는 예시로 쓴다. [독립 실험 선별·평가 원장](https://github.com/ahnsh03/2026-2-CURVE/releases/tag/curve-independent-20261208)

## 검수 챌린지와 연구 결과에 쓸 기존 자료

| 자료 | 사용할 수 있는 범위 |
|---|---|
| [프레임 색인](../baselines/downstream_validation_20261202/frame_index.json)과 [이미지 원본](../baselines/downstream_validation_20261202/frames/) | 같은 지점에서 6개 날씨 × 2개 시각에 고정한 12장이다. 각 항목의 `files`에서 RGB, 차선 GT 마스크, r3/r4 예측 마스크 및 오버레이 경로를 얻는다. 장면별 IoU와 해시도 있다. 이 파일은 표시용이며 주행 동영상이나 학습 후보에서 실제 선별된 12장의 표본으로 해석할 수 없다. |
| [현재 온라인 모델](../../models/online/current.json) · [ROS 재생 기록](../../models/review/gp-cumulative-joint28-20261208/ros_replay.json) | 12월 8일 배포본은 누적 3회차 차선 모델과 그 모델용 통합 28열 GP로 화면 표시와 클립 저장을 판단한다. 카메라 프레임 재생에서 클립 1건이 열리고 닫혔다. |
| [공개 시연](../../sites/curve/dist/assets/monitor/straight-drive-review.mp4) · [촬영 기록](../../sites/curve/dist/assets/monitor/straight-drive.json) | 직선 구간에서 맑은 낮에서 눈 오는 새벽으로 바꾸며 주행했다. 8.3초에 실제 녹화를 시작해 33.4초에 종료했다. 클립의 원본 JPEG 79장과 저장 해시를 대조했다. |
| [이전 PID 주행 모니터 영상](../../sites/curve/dist/assets/monitor/joint28-pid.mp4) · [촬영 기록](../../sites/curve/dist/assets/monitor/joint28-pid.json) | 원본 m-v6 마스크, 분할 0의 통합 GP28, 같은 프레임의 별도 r4 녹화기를 주행 중 함께 실행했다. 39.3초에 검수 후보, 45초에 실제 녹화, 56.2초에 메모리 대기로 돌아온다. [표시 항목 해설](monitor.md) |
| [이전 r4 전용 영상](../../sites/curve/dist/assets/monitor/online-pid.mp4) · [촬영 및 검증 기록](../../sites/curve/dist/assets/monitor/online-pid.json) | 새 PID 주행 중 전방 RGB가 도착할 때마다 r4 인지 모델과 품질·검수 GP를 실행하고 같은 프레임 위에 마스크를 그린 실제 HUD다. 33.5초 예상 IoU 0.830, 40초 0.423이고 검수 점수 0.962로 실제 클립 저장을 시작했다. 51.2초에 모니터링으로 복귀한다. 이 IoU는 GT 대조 점수가 아니다. |
| [PID 주행 영상과 촬영 기록](../../sites/curve/dist/assets/recorder/pid-drive.json) | `A2256W000334`에서 같은 차량이 맑은 13시 → 비 오는 13시 → 비 오는 18시 순으로 달린 60초다. 거리·속도는 차량 텔레메트리, 기상 전환은 제어 요청과 확인 응답 시각, 녹색 차선은 촬영 후 동일한 전방 RGB에 적용한 m-v6 EMA에서 얻었다. 공개 기록에는 체크포인트·원본 프레임·마스크 해시가 있다. |
| [r4 ROS 시연 자료](../baselines/downstream_validation_20261202/videos/)와 [이전 영상 색인](../baselines/downstream_validation_20261202/existing_media_index.json) | r4 60초 영상은 정차 상태에서 환경을 바꿔 기록 상태 전이를 확인한 자료다. 이전 연속 주행 영상은 별도 r3 기록이다. 두 이전 영상은 같은 경로의 전후 비교 쌍으로 편집할 수 없다. |
| [12월 2일 실험 인계](../baselines/downstream_validation_20261202/PROJECT_PAGE_HANDOFF.md) · [초기 모델의 희소 환경 실험](../baselines/early_stage_selection_20261202/PROJECT_PAGE_HANDOFF.md) | 수치·그림·기존 영어 설명의 출처다. 희소 환경 실험은 별도 후보 풀과 모델을 사용했다. 새 결과가 들어오면 회차와 비교 대상을 명시해 추가한다. |
