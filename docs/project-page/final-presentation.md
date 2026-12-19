# CURVE 최종 발표 · 영어 8분

**같은 수의 장면을 검수할 때 실제 오류를 더 찾는가? 그렇게 고른 장면으로 다른 도로의 차선 IoU를 높일 수 있는가?** 보닛 반사 사례로 선별 방법을 소개하고, 같은 m-v6에서 다시 시작한 독립 실험과 방식별 직전 모델을 이어간 누적 실험으로 답한다. 기존 PPT와 PDF의 **1 → 2 → 3 → 4 → 5 → 6 → 9 → 7쪽** 순서로 발표한다. 슬라이드 쇼에서 6쪽 설명 후 `9`와 Enter, 누적 표 설명 후 `7`과 Enter를 누른다. 8쪽의 특징 수 비교는 질문용이다. [편집용 PowerPoint](CURVE-final-talk.pptx) · [슬라이드 PDF](CURVE-final-talk.pdf) · [한국어 결과표](independent-study.md) · [가중치와 원장](../experiments/controlled-202612/README.md)

| 대목 | 발표에 넣을 근거 | 해석 범위 |
|---|---|---|
| 품질 추정 | 새 세션 40,937장에서 프레임별 IoU 추정 MAE는 GP 0.0623, RF 0.0707, OLS 0.0875 | 같은 m-v6, 같은 69개 링크의 새 주행 두 묶음 |
| 실용적 효과 | 검수 12,288장당 중요 오류 GP 11,907장, 무작위 4,827장. GP 수율 96.90%, 전체 중요 오류 중 회수 50.02% | 사람의 실제 검수 시간·라벨 비용은 측정하지 않음. 관련 점수에는 IoU와 공간 오류 예측이 함께 들어감 |
| 적용 결과 | 독립 3회 평균 재학습 시험 IoU에서 무작위 대비 OLS +2.12%p, RF +2.25%p, GP +2.11%p. 9개 대응 비교 모두 양수 | 같은 모델·시드·학습 예산의 효과. GP, RF, OLS의 우열은 평가 질문에 따라 달라짐 |
| 누적 적용 | 신규 라벨 4,096·8,192·12,288장에서 GP의 무작위 대비 차이는 +2.74·+0.41·+0.45%p | 공통 시험 2,160장, 방식별 한 학습 경로. 1단계는 독립 1회차 재사용 |

## 1 · 0:00–0:50 · How well did the model draw the lanes?

**화면** 2회차의 맑은 06시, 보닛 왼쪽에 빛이 반사된 실제 편입 장면이다. 같은 영역을 확대한 카메라와 m-v6 추론을 나란히 보여준다. 보닛에서 청록색으로 칠해진 부분을 가리키고, 다음 장에서 전체 프레임의 정답을 공개한다.

**English notes**

Look at the bright streak on the lower left. It is on our own hood. The left view is the camera image. On the right you can see the same reflection painted turquoise by the lane model. You can spot the mistake here. On a stormy drive the same model followed the paint well. Weather alone tells us little about which mask needs review. Could we find scenes like this in hours of unlabeled driving video? CURVE uses signals from the image and the model’s prediction to decide which frames a reviewer should open first. This example came from the review list on our second collection.

## 2 · 0:50–1:45 · Learn what a good mask looks like

**화면** 같은 장면의 전체 참조 마스크를 공개한다. 보닛의 밝기는 카메라에서, 차선으로 예측한 면적과 불확실성은 인지모델에서 얻는다고 짚는다. 이 장면의 GP 예상 IoU는 0.122, 전체 프레임 실측은 0.052다. 웹 방법 절에서 9영역 그림과 입력 종류별 비교를 펼칠 수 있다.

**English notes**

Here is the reference. Both lane markings curve along the road and the hood is clear. We measure the overlap between the prediction and the reference on a scale from zero to one. That gives us a training target called intersection over union, or IoU. For a new frame we use 28 clues. Hood brightness comes from the camera. Lane coverage and uncertainty come from the model. In our feature experiments, combining the two gave more accurate estimates than the camera alone. Here the GP estimated 0.122 before selection. When we opened the reference, the measured IoU for the whole frame was 0.052.

## 3 · 1:45–2:40 · Freeze the estimator before the next drive

**화면** 1회차 20,480장 개발, 2회차 20,468장·3회차 20,469장 새 세션. 비교 대상 세 모델의 입력과 과거 라벨 예산을 고정한다. 아래 한 줄로 ‘후보에서 추정 오차 측정 / 다른 도로에서 재학습 효과 측정’을 구분한다.

**English notes**

We collected three batches of about twenty thousand frames each. We developed the estimator on the first collection, fitting on other roads before scoring a held-out road. We then froze it for two new recording sessions on the same 69 links. Linear regression, random forest and the Gaussian process used the same 28 features and the same earlier labels. Each method selected 4,096 frames per collection. Only after the lists were fixed did we open the corrected simulator labels to score the choices and train the lane models.

## 4 · 2:40–3:40 · An average IoU error of 0.062 on new drives

**화면** 추정값 대 실측값 밀도 그림. 대각선 위는 실측이 더 높은 프레임이다. 옆에는 새 두 세션만 합친 MAE 표와 ±0.10 이내 79.0%를 표시한다. 3회 평균 0.0668은 질문에 답할 때만 쓴다. [원수치와 그림](https://ahnsh03.github.io/2026-2-CURVE/paper/#quality)

**English notes**

Each square groups frames with similar scores. The horizontal axis is the estimate. The vertical axis is the overlap we measured when we opened the reference mask. Across the two new sessions, the average absolute error was 0.062 IoU for the Gaussian process, 0.071 for random forest and 0.088 for linear regression. About 79 in every 100 GP estimates were within one tenth of the measured IoU. Now we can ask what that accuracy buys a reviewer with time to open only one frame in five.

## 5 · 3:40–4:50 · A fixed review budget finds more errors

**화면** 100장 검수당 같은 축에서 무작위 39.3, OLS 96.9, RF 97.3, GP 96.9. 전체 오류 중 회수율의 분모 23,803은 각주에 둔다. [선별 표](https://ahnsh03.github.io/2026-2-CURVE/paper/#review)

**English notes**

A useful score should help someone decide where to look. Each method selected exactly four thousand and ninety-six frames per collection. We counted a frame once if the corrected labels confirmed a missing or extra near lane, or a false marking high in the image or on the hood. Across the three collections, GP selection returned eleven thousand nine hundred and seven such frames. At exactly the same budget, random sampling returned four thousand eight hundred and twenty-seven. That is about 97 versus 39 confirmed errors for every hundred frames reviewed. All three learned methods gave similar yields. About half of all known important error frames were recovered by GP. We measured the yield of a fixed review list. Actual savings in annotator time would require a timed human review study.

## 6 · 4:50–6:05 · Does that help retraining?

**화면** 각 모델이 같은 m-v6에서 시작한 독립 실험 12건. 도로·날씨·시각을 동일 가중한 시험 IoU와 같은 회차 무작위 대비 차이를 제시한다. 각 가로선은 한 회차 세 방식의 최솟값과 최댓값을 잇는다. 세 회차 모두 0 오른쪽에 있다는 점을 먼저 가리킨다. [대응 비교 그림](https://ahnsh03.github.io/2026-2-CURVE/paper/#retraining)

**English notes**

First, we restarted the same lane model for each of the three collections. We trained each branch for eighteen thousand steps with the same batch composition and four thousand and ninety-six new labels. For evaluation we used three separate test roads. Each road, weather and hour combination had the same weight. Look at the three lines. Each compares the learned selectors with random sampling on one collection. All nine differences are positive. Random forest had the highest average test IoU at 67.07 percent, followed by linear regression and GP, both close to 67 percent. Random sampling reached 64.82 percent. The winner changed across collections, but the advantage over random appeared in all three.

## 9 · 6:05–7:20 · Following each model through three rounds

**화면** 9쪽에서 같은 4,096장 열을 먼저 가리킨다. 독립 1회차 체크포인트를 그대로 쓴 값이다. 그다음 8,192장과 12,288장 열에서 각 방식과 같은 열의 무작위를 비교한다. [누적 원수치](../../scripts/experiments/cumulative_corrected_20261208/results/cumulative.csv)

**English notes**

Now follow each method through time. The first column starts at the same baseline. The first update reuses the four models we just saw. For each later update, a branch scored new images with its own previous model, kept its earlier training data and added another 4,096 labels. Look across the GP row and compare it with random at each budget. Its lead was 2.74 percentage points after the first update, 0.41 after the second and 0.45 after the third. At the end, GP scored 69.09 percent and random scored 68.64. Linear regression finished just above random and random forest finished just below it. We observed one path per method on the same test roads.

## 7 · 7:20–8:00 · What a reviewer can use

**화면** 같은 예산의 검수 효과와 독립·누적 결과를 요약한다. 웹의 세 사례로 이어지는 링크와 가중치 링크를 둔다. 라벨 교정은 질문이 있을 때 웹에서 시연한다.

**English notes**

With the same review budget, GP found about 97 important error frames per hundred reviewed. Random sampling found 39. All three learned selectors also improved independent retraining over random. When we carried the models forward, the gap narrowed. The final gain for GP was under half a percentage point. These are results for one lane model on three test roads. The page shows these comparisons and an offline use for existing labels. When estimated and measured IoU disagree, a reviewer can check the annotation. Thank you.

## 질문이 나오면

- **원래 데이터에서도 성능이 유지됐나?** 기존 1,404장의 전체 픽셀 IoU는 m-v6 89.55%, 누적 최종 무작위 88.95%, OLS 89.06%, RF 89.09%, GP 89.03%였다. GP는 기존셋에서 0.52%p 하락했다. 본문의 69.09%는 다른 도로 2,160장에서 432개 조건을 동일 가중한 IoU다. [두 시험의 원수치](../../scripts/experiments/cumulative_corrected_20261208/results/cumulative.csv)

- **라벨이 필요 없는가?** 이전 주행의 라벨이 선별기 학습에 필요하다. 새 후보를 점수화할 때 RGB와 인지모델 출력만 본다. 후보 정답은 선택을 마친 뒤 실측 또는 재학습에 사용한다.
- **0.0623은 93.77% 정확도인가?** MAE는 프레임별 절대 오차의 평균이다. 0–1 IoU에서 0.0623이고, 0.10 이내는 79.03%, 90번째 백분위 절대 오차는 0.1373이다. 연속된 프레임이 있어 독립 표본 수로 유의성을 주장하지 않는다.
- **어떤 특징이 도움이 됐나?** 같은 개발 576장에서 영상 특징만 쓰면 GP의 차선 IoU 추정 MAE가 0.0892, 인지 출력만 쓰면 0.0649, 두 묶음을 함께 쓰면 0.0629였다. 이 사례에서는 인지 출력에 큰 단서가 있었고 영상 특징을 추가한 이득은 작았다. [실험 조건과 입력별 비교](evidence.md#무엇을-보면-정답-없이-차선-iou를-추정할-수-있나)
- **왜 28열인가?** 영상의 색·밝기 등 10개와 인지 출력의 면적·확률·불확실성·근원거리 차이 18개를 남겼다. 별도 교정 전 개발 20,480장에서 학습 ID와 GP 절차를 맞췄을 때 통합 28/49/69열의 MAE는 0.08365/0.08639/0.08517이었다. 최종 새 주행의 0.0623은 교정 라벨로 검증한 동결 추정기의 성적이다. [특징 목록과 비교](../../scripts/experiments/curve_feature_width_20261207/)
- **GP가 가장 안정적인가?** 세 수집 묶음에서 추정 MAE의 순위가 반복됐다. 재학습 평균은 RF가 높고 회차별 1위도 바뀌었다. 새 두 세션을 링크 안에서 합치면 GP의 MAE가 RF보다 낮은 곳은 69곳 중 50곳이다. 링크 동일 비중 MAE는 GP 0.0626, RF 0.0712다. 단일 시드이므로 학습 안정성·통계적 우월성에는 추가 증거가 필요하다. [도로별 수치](https://ahnsh03.github.io/2026-2-CURVE/paper/#quality-roads)
- **GP와 RF 중 어떤 것을 선택하나?** 점수의 수치 정확도를 우선하면 이 m-v6 실험에서는 GP가 유리하다. 같은 검수 예산에서 RF의 중요 오류 발견은 11,957장, GP는 11,907장이었다. 학습 비용·실장 속도 비교는 이번 독립 연구의 성능 지표에 포함하지 않았다.
- **왜 누적 실험을 별도로 보나?** 독립 3회는 모두 m-v6로 돌아간다. 누적 2·3단계는 각 방식이 자기 직전 모델과 과거 편입분을 이어받아 모델 의존 18개 특징을 다시 추출한다. 1단계 4개는 두 설계가 공유한다. [단계별 결과와 상태](https://ahnsh03.github.io/2026-2-CURVE/paper/#cumulative)
- **오류를 잘 찾았는데 왜 마지막 IoU 차이는 작았나?** GP 경로의 3단계 직전 모델은 후보 20,469장 중 907장에서 중요 오류를 냈다. 639장을 찾아 회수율은 70.45%였고, 검수한 4,096장 기준의 수율은 15.60%였다. 모든 오류를 찾아도 그 예산에서 수율 상한은 22.14%였다. 오류 장수와 재학습 이득은 별도로 측정했다. 더 복잡한 모델에서 이득이 커지는지는 후속 가설이다. [부모별 선별 원장](../../scripts/experiments/cumulative_corrected_20261208/results/cumulative_selection.csv)
- **부모 모델이 달라져도 0.0623을 유지하나?** 누적 선별 때 각 단계의 직전 차선 모델에 맞춰 다시 보정한 GP의 MAE는 2단계 0.1735, 3단계 0.0476이었다. 2단계에서는 평균 0.5866으로 예측했지만 실측 평균은 0.7349였다. 부모·과거 편입 라벨·후보 수집 묶음이 함께 변하므로 한 요인을 원인으로 지목하기 어렵다. 방식별 부모도 달라 이 단계의 MAE 순위로 추정기 자체를 비교하지 않는다. [부모별 후보 추정 원장](https://ahnsh03.github.io/2026-2-CURVE/paper/#quality-transfer)
- **기존 라벨에 문제가 있어도 찾을 수 있나?** 교정 전 GP는 맑은 교차로의 IoU를 0.503으로 추정했고 당시 실측은 0.124였다. 유도 점선 10개를 고치자 같은 예측이 0.655로 측정됐다. 1회차에서 추정 IoU가 원 라벨 실측을 크게 웃돈 순으로 4,096장을 검토하면 확정 교정 1,988장 중 638장이 포함됐다. 이 후향적 결과의 범위는 시뮬레이터의 해당 점선 오류다. [웹에서 원 라벨과 검수본 전환](https://ahnsh03.github.io/2026-2-CURVE/paper/#label-audit)
