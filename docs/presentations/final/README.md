# CURVE 최종 발표 검토 · 2026년 12월 9일

[최종 발표 PPTX · 15장](CURVE_ML_final_presentation.pptx) · [영어 발표 대본](CURVE_final_presentation_script.txt)

9~12쪽의 MAE, 오류 선별 그래프, 시간대별 독립 재학습 표, 누적 재학습 표와 14쪽의 성능 차이는 실험 원장과 표시 자릿수까지 일치한다. 발표에서 가장 선명한 결론은 **GP가 이 비교에서 차선 IoU를 가장 정확하게 추정했고, 같은 검수 예산으로 무작위보다 2.47배 많은 주요 오류 장면을 찾았다**는 것이다. 재학습에서는 독립 3회 평균과 누적 마지막 단계의 1위가 달랐다.

## 발표 전에 손볼 곳

| 쪽 | 발견 사항 | 제안 |
|---|---|---|
| 4 · IoU 설명 | 같은 장면이지만 왼쪽 카메라는 원본의 왼쪽 아래 440×248픽셀, 오른쪽 GT는 전체 640×360픽셀이다. 같은 위치의 차선을 눈으로 비교하기 어렵다. | 3쪽의 확대 예시는 살리고, 4쪽은 [전체 프레임의 예측](../../../sites/curve/dist/assets/hood-reflection/prediction.webp)과 [같은 범위의 정답](../../../sites/curve/dist/assets/hood-reflection/reference.webp)을 같은 크기로 배치한다. 캡션은 ‘차선 예측’과 ‘차선 정답’으로 쓰면 IoU의 두 대상이 바로 보인다. |
| 8~9 · 평가 대상 | 1,400장, 40,937장, 2,160장은 각각 다른 질문에 쓰인다. | 1,400장은 **도로 분할당 품질 추정기 학습량**, 40,937장은 **같은 69개 링크에서 새로 촬영한 2·3회차의 추정 평가량**, 2,160장은 **별도 시험 도로에서 재학습한 차선 모델을 평가한 공통 시험량**으로 말한다. [실험 설계](../../project-page/independent-study.md) |
| 10 · 검수 수율 | GP 96.9%는 검수한 장면 중 주요 오류가 있었던 비율이다. 오류 장면 전체를 분모로 둔 GP 회수율은 50.0%다. RF의 검수 수율도 97.3%였다. | 대본에서 이미 구분한 두 분모를 유지하고, 슬라이드의 ‘실제 차선 인식 오류’를 그래프와 같은 ‘주요 오류’로 맞춘다. [선별 원장](../../../sites/curve/dist/results/independent/summary.csv) |
| 11 · 야간과 희소 오류 | 야간에는 기본 모델 14.50%, 무작위 재학습 55.60%, GP 재학습 59.48%다. 아래 RD20 수치는 별도 무작위 누적 실험이다. | 동일 예산에서 **GP가 무작위보다 야간 +3.88%p**, 새벽·해질녘 +2.18%p, 주간 −0.16%p였다고 설명한다. RD20에서 오류 비율이 낮아진 현상에는 모델 갱신과 이미 뽑힌 장면 제거가 함께 작용할 수 있다. 희소 오류 *선별*의 직접 근거로는 같은 RD20 첫 후보 풀에서 4,096장씩 뽑은 GP 2,856건과 무작위 695건을 쓸 수 있다. 이 비교에서 GP의 RD20 누적 재학습 성능까지 측정한 것은 아니다. [시간대별 원장](../../../sites/curve/dist/results/independent/confirmation_dayparts.csv) · [RD20 무작위 누적](../../../sites/curve/dist/results/rd20-rounds.csv) · [첫 선별 재현](../../../sites/curve/dist/results/rd20-selection-replay.json) |
| 12·14 · 재학습 결론 | GP의 독립 평균 +2.11%p와 누적 최종 +0.45%p는 모두 무작위 대비 차이다. | 독립 3회 평균은 **RF 67.07%, GP 66.93%, 무작위 64.82%**였다. 방식당 한 시드인 누적 실험에서는 **GP 69.09%, 무작위 68.64%**로 끝났다. GP의 일관된 재학습 우위나 통계적 유의성까지 주장하기에는 범위가 좁다. [독립 평균](../../../sites/curve/dist/results/independent/summary.csv) · [누적 원장](../../../sites/curve/dist/results/independent/cumulative-endpoints.csv) |
| 15 · 연락처 | 화면에는 `ahnsh03@inah.edu`로 적혀 있다. | 영문 순서 오타 가능성이 있다. 실제 수신 주소를 확인해 수정하거나 연락처 대신 이미 검증된 프로젝트 QR만 사용한다. 1·15쪽 팀원 순서는 안승현·손재호·장원태이고, 공개 Paper에는 Ahn·Jang·Son 순서다. |

**14쪽에서 그대로 읽을 수 있는 문장**

> GP gave the most accurate IoU estimates and found 2.47 times as many important error frames as random sampling. For retraining, RF had the highest average across the three independent runs. GP finished highest in the single cumulative run for each method.

## 원본 파일 점검

- **9쪽** · 새 주행 MAE는 OLS 0.0875, RF 0.0707, GP 0.0623이다. GP가 실측 IoU의 ±0.10 안에 든 프레임은 32,351/40,937장(79.0%)이었다. [품질 추정 원장](../../../sites/curve/dist/results/independent/quality-diagnostics.csv)
- **10쪽** · PPT에 내장된 그래프 값은 무작위 39.2822%, GP 96.8994%다. 양쪽 모두 분모가 12,288장이며, 주요 오류는 각각 4,827장과 11,907장이었다. [방식별 집계](../../../sites/curve/dist/results/independent/summary.csv)
- **13쪽** · 영상은 PPT에 내장되어 있다. 386프레임을 초당 20프레임으로 재생하는 19.3초 영상으로, 원본의 두 배속이다. 영상 기준 눈 오는 새벽으로 바뀌는 시점은 약 1.5초, 녹화 시작은 4.3초, 종료는 16.9초다. 대본의 3초 설명 시작과 17초 마무리는 이 흐름에 맞는다. [촬영 원장](../../../sites/curve/dist/assets/monitor/snow-drive.json)
- **1·15쪽** · 두 QR의 최종 목적지가 [공개 Paper](https://ahnsh03.github.io/2026-2-ML/paper/)임을 확인했다. 15장 모두 별도 영어 대본이 PPT 발표자 노트와 일치한다. 노트상 배정 시간의 합은 영상 포함 7분 8초다.
