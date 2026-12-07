# CURVE 최종 발표 · 영어 8분

발표의 중심 질문은 **“새 프레임의 정답을 그리기 전에, 차선 마스크가 얼마나 잘 맞았는지 알 수 있는가?”**다. GP는 m-v6에 대해 세 수집 묶음 모두에서 가장 작은 IoU 추정 오차를 냈다. 같은 검수 예산에서 실제 중요 오류를 얼마나 찾았는지 보여주고, 재학습은 한 차선 인지모델에서 이 점수를 활용한 예시로 마무리한다. [영문 프로젝트 페이지](https://ahnsh03.github.io/2026-2-ML/) · [편집용 PowerPoint](CURVE-final-talk.pptx) · [슬라이드 PDF](CURVE-final-talk.pdf) · [가중치와 원장](../experiments/controlled-202612/README.md)

| 대목 | 발표에 넣을 근거 | 해석 범위 |
|---|---|---|
| 가장 강한 주장 | 동결한 GP가 새 세션 40,937장의 IoU를 MAE 0.0623으로 추정. RF 0.0707, OLS 0.0875. 같은 입력·동일 학습 라벨 | 같은 69개 링크를 다시 수집한 MORAI 영상과 m-v6. 다른 인지모델은 재보정 및 평가가 필요 |
| 실용적 효과 | 검수 12,288장당 중요 오류 GP 11,907장, 무작위 4,827장. GP 수율 96.90%, 전체 중요 오류 중 회수 50.02% | 사람의 실제 검수 시간·라벨 비용은 측정하지 않음. 관련 점수에는 IoU와 공간 오류 예측이 함께 들어감 |
| 적용 결과 | 독립 3회 평균 재학습 시험 IoU에서 무작위 대비 OLS +2.12%p, RF +2.25%p, GP +2.11%p. 9개 대응 비교 모두 양수 | 같은 모델·시드·학습 예산의 효과. GP, RF, OLS의 우열은 평가 질문에 따라 달라짐 |
| 질의응답용 | 교정 전 개발 자료의 특징 수 비교, 누적 곡선, 시간대별 효과, GT 교정 사례 | 개발 단계와 최종 성과, 단계별 모델의 부모, 추정 오차와 운전 안전을 각각 구분 |

## 1 · 0:00–0:50 · How well did the model draw the lanes?

**화면** CURVE 제목과 영어 이름을 제시한다. 같은 13시의 폭풍우 진입로 예측(실측 IoU 0.885)과 비가 오는 횡단보도 예측(0.135)을 나란히 둔다. 기상 악화 정도만으로 두 장면의 품질을 설명하기 어렵다는 질문을 던진다. 두 장은 의도적으로 고른 설명 사례다. 요약 통계는 4번에서 제시한다.

**English notes**

Look at these two predictions. In the storm on the left, the model follows the visible lane paint surprisingly well. In the rainy crosswalk on the right, much less of its prediction matches the reference. Both scenes were recorded at one in the afternoon. If you had just received a folder of unlabeled video, which frame would you open first? CURVE asks whether we can answer that question using the camera image and the lane model’s own output. We tested it first as a measurement problem, and then as a way to spend a fixed review budget.

## 2 · 0:50–1:55 · Learn what a good mask looks like

**화면** 9영역이 그려진 실제 편입 프레임과 추정값 0.204, 측정값 0.135를 보여준다. 이전 라벨로 학습 → 새 RGB·예측 마스크의 28열 → 예상 IoU → 사후 GT 공개의 순서를 따라간다. 영상이 필요하면 대표 영상 0:39–0:45로 이 장의 설명 일부를 대체한다. 데모의 GP 버전과 최종 실험 버전을 구분한다.

**English notes**

For earlier labeled drives we can measure the overlap between a predicted lane mask and its reference. That overlap is intersection over union, or IoU. It ranges from zero to one. We use those measurements to train a second model. When a new frame arrives, it receives 28 features from nine regions of the camera image and the predicted segmentation. Some describe the scene, such as brightness near the hood. Others describe what the perception model actually drew. For this frame the GP estimated an IoU of 0.204. Later, the reference gave 0.135. We also estimate spatial errors, because missing a marking near the car and drawing one on the hood give reviewers different reasons to inspect a frame.

## 3 · 1:55–3:00 · Freeze the estimator before the next drive

**화면** 1회차 20,480장 개발, 2회차 20,468장·3회차 20,469장 새 세션. 비교 대상 세 모델의 입력과 과거 라벨 예산을 고정한다. 아래 한 줄로 ‘후보에서 추정 오차 측정 / 다른 도로에서 재학습 효과 측정’을 구분한다.

**English notes**

To make the comparison fair, ordinary least squares, random forest and the Gaussian process received the same inputs. Each geographic fold used the same fourteen hundred previously labeled examples. For the development collection, the estimator scoring a road had been fitted on other roads. We then froze those estimators and scored two new collections. They were new recording sessions over the same network of 69 links. For evaluation, we joined the corrected simulator labels after selection. This gives us two separate tests: quality prediction on candidate frames, and, later, performance of a retrained lane model on three separate test roads. The second test cannot tell us how accurate an individual quality estimate was. We measured that directly in the first test.

## 4 · 3:00–4:35 · An average IoU error of 0.062 on new drives

**화면** 추정값 대 실측값 밀도 그림. 대각선 위는 실측이 더 높은 프레임이다. 옆에는 새 두 세션만 합친 MAE 표와 ±0.10 이내 79.0%를 표시한다. 3회 평균 0.0668은 질문에 답할 때만 쓴다. [원수치와 그림](https://ahnsh03.github.io/2026-2-ML/#quality)

**English notes**

Each square in this figure groups frames with similar scores. Read the estimate along the bottom and the measured overlap up the side. On the diagonal the two agree. The darkest cells show where many frames landed. Across the forty thousand nine hundred and thirty-seven frames in the two new sessions, the GP’s average absolute error was 0.062 IoU. Random forest gave 0.071 and linear regression gave 0.088. Using only the median of the earlier fitting labels gave 0.260. In practical terms, about 79 of every 100 GP estimates were within one tenth of the measured IoU. There is still visible spread. Estimates between 0.4 and 0.6 had an average error of 0.110. A reviewer should treat a middle-range score as a reason to inspect the image. The GP had the lowest error in each collection, including the development collection.

## 5 · 4:35–5:45 · A fixed review budget finds more errors

**화면** 100장 검수당 같은 축에서 무작위 39.3, OLS 96.9, RF 97.3, GP 96.9. 전체 오류 중 회수율의 분모 23,803은 각주에 둔다. [선별 표](https://ahnsh03.github.io/2026-2-ML/#review)

**English notes**

A useful score should help someone decide where to look. Each method selected exactly four thousand and ninety-six frames per collection. We counted a frame once if the corrected labels confirmed a missing or extra near lane, or a false marking high in the image or on the hood. Across the three collections, GP selection returned eleven thousand nine hundred and seven such frames. At exactly the same budget, random sampling returned four thousand eight hundred and twenty-seven. That is about 97 versus 39 confirmed errors for every hundred frames reviewed. All three learned methods gave similar yields. About half of all known important error frames were recovered by GP. We measured the yield of a fixed review list. Actual savings in annotator time would require a timed human review study.

## 6 · 5:45–7:05 · Does that help retraining?

**화면** 각 모델이 같은 m-v6에서 시작한 독립 실험 12건. 도로·날씨·시각을 동일 가중한 시험 IoU와 같은 회차 무작위 대비 차이를 제시한다. 각 회차의 점을 평균보다 먼저 가리킨다. [대응 비교 그림](https://ahnsh03.github.io/2026-2-ML/#retraining)

**English notes**

As one downstream application, we used the selected and labeled frames to retrain the lane model. Every independent run started from the same checkpoint. We held the new label budget, replay data and number of updates fixed. For this question we used a separate test set of two thousand one hundred and sixty frames, giving equal weight to each road, weather and hour combination. Across three collections, all nine learned selections beat their matched random run. Average test IoU was 64.82 percent for random sampling, 66.94 for linear selection, 67.07 for random forest and 66.93 for GP. The average advantage was about two percentage points. Random forest had the highest average here. GP had the most accurate quality estimates earlier. These are different outcomes, and we report both. When each method carried its own model through three rounds, GP finished highest at 69.09 percent, 0.45 points above random. We observed one training path per method.

## 7 · 7:05–8:00 · What a reviewer can use

**화면** 한 문장과 대표 수치 두 개로 닫고 프로젝트 페이지·가중치 링크를 둔다. 종료 화면에 누적·GT·입력열 세부 표를 추가하지 않는다.

**English notes**

The strongest result is that a small supervised estimator could predict how well this lane model’s mask would match a future label. In two new drives the GP had about six hundredths of IoU error on average. Using estimated quality together with spatial error scores gave reviewers a list rich in confirmed mistakes. For this perception model that list also supported retraining. When the lane model changed, the recalibrated GP’s average error was 0.174 at the next stage and 0.048 at the following one. The quality score needs checking again on each new parent. Extending the approach to a driving policy would also require an outcome appropriate to that policy. Our page includes the measured results, the model weights and an online monitor demonstration. Thank you.

## 질문이 나오면

- **라벨이 필요 없는가?** 이전 주행의 라벨이 선별기 학습에 필요하다. 새 후보를 점수화할 때 RGB와 인지모델 출력만 본다. 후보 정답은 선택을 마친 뒤 실측 또는 재학습에 사용한다.
- **0.0623은 93.77% 정확도인가?** MAE는 프레임별 절대 오차의 평균이다. 0–1 IoU에서 0.0623이고, 0.10 이내는 79.03%, 90번째 백분위 절대 오차는 0.1373이다. 연속된 프레임이 있어 독립 표본 수로 유의성을 주장하지 않는다.
- **왜 28열인가?** 같은 20,480장·같은 학습 ID·같은 GP로 확인한 개발 비교에서 통합 28/49/69열의 MAE는 0.08365/0.08639/0.08517이었다. 이 수치는 교정 이전 비교이고 최종 독립 실험의 머리 수치와 직접 비교하지 않는다. 69열이 모든 상황에서 불필요하다는 결론까지는 내릴 수 없다. [특징 목록과 비교](../../scripts/experiments/curve_feature_width_20261207/)
- **GP가 가장 안정적인가?** 세 수집 묶음에서 추정 MAE의 순위가 반복됐다. 재학습 평균은 RF가 높고 회차별 1위도 바뀌었다. 새 두 세션을 링크 안에서 합치면 GP의 MAE가 RF보다 낮은 곳은 69곳 중 50곳이다. 링크 동일 비중 MAE는 GP 0.0626, RF 0.0712다. 단일 시드이므로 학습 안정성·통계적 우월성에는 추가 증거가 필요하다. [도로별 수치](https://ahnsh03.github.io/2026-2-ML/#quality-roads)
- **GP와 RF 중 어떤 것을 선택하나?** 점수의 수치 정확도를 우선하면 이 m-v6 실험에서는 GP가 유리하다. 같은 검수 예산에서 RF의 중요 오류 발견은 11,957장, GP는 11,907장이었다. 학습 비용·실장 속도 비교는 이번 독립 연구의 성능 지표에 포함하지 않았다.
- **왜 누적 실험을 별도로 보나?** 독립 3회는 모두 m-v6로 돌아간다. 누적 2·3단계는 각 방식이 자기 직전 모델과 과거 편입분을 이어받아 모델 의존 18개 특징을 다시 추출한다. 1단계 4개는 두 설계가 공유한다. [단계별 결과와 상태](https://ahnsh03.github.io/2026-2-ML/#cumulative)
- **누적 3단계의 최종 성능은?** 무작위 68.64%, OLS 68.66%, RF 68.36%, GP 69.09%였다. 같은 시험 2,160장에서 4,096장 단계의 세 학습 방식은 무작위보다 2.74~3.52%p 높았다. 8,192장에서는 0.33~0.41%p였다. 12,288장의 무작위 대비 차이는 OLS +0.03%p, RF -0.27%p, GP +0.45%p였다. 이 경로의 최종 최고값은 GP 69.09%였다. 이 경로에서는 선별 방식 간 재학습 격차가 초기보다 작아졌다. [공통 시험·가중치 계보](https://ahnsh03.github.io/2026-2-ML/#cumulative)
- **부모 모델이 달라져도 0.0623을 유지하나?** 누적 선별 때 각 단계의 직전 차선 모델에 맞춰 다시 보정한 GP의 MAE는 2단계 0.1735, 3단계 0.0476이었다. 2단계에서는 평균 0.5866으로 예측했지만 실측 평균은 0.7349였다. 부모·과거 편입 라벨·후보 수집 묶음이 함께 변하므로 한 요인을 원인으로 지목하기 어렵다. 방식별 부모도 달라 이 단계의 MAE 순위로 추정기 자체를 비교하지 않는다. [부모별 후보 추정 원장](https://ahnsh03.github.io/2026-2-ML/#quality-transfer)
- **시뮬레이터 GT도 틀릴 수 있나?** 맑은 교차로 예시의 점선 10개를 차선으로 바로잡자 같은 모델의 실측 IoU가 0.124에서 0.655로 바뀌었다. 라벨 검수 확장 가능성을 보여주는 한 사례다. 자동 라벨 오류 검출기의 정밀도는 측정하지 않았다. [원본·예측·라벨 비교](https://ahnsh03.github.io/2026-2-ML/#scene-comparison)
