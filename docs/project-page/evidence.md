# CURVE 페이지에 사용할 근거

[페이지 준비 시작점](README.md) · [팀 실험 목차](../experiments/README.md)

## 어떤 수치를 어느 질문에 쓸 수 있는가

| 질문 | 관측과 범위 | 원자료 |
|---|---|---|
| 같은 검수 장수로 얼마나 많은 오류 장면을 찾았나? | 12월 5일 기록의 오프라인 개발 1회차. 원 m-v6 후보 20,480장 중 4,096장을 선택했을 때 중요 오류 장면은 통합 GP28 선별 3,812장, 무작위 1,594장이다. 중요 오류는 근거리 누락·오검출 또는 상부·보닛 오검출이 있는 프레임 단위로 센다. 시간 절약률과 후속 회차 재현 여부는 별도 질문이다. | [날짜별 실험 목차](../experiments/README.md)에서 `비교차로_환경임계_회차평가_20261205.md`의 ‘특징 선택’ 참조. 준비 시점에 원문은 팀 작업 트리에 있으며 공개 브랜치 수록 여부는 게시 전에 확인한다. |
| 같은 10% 예산으로 오류의 어느 부분을 회수했나? | 12월 2일 r4 확인 2,160장. 216장 검수 예산에서 전체 **가중 오류 점수**의 20.72%를 회수했다. 같은 예산의 무작위 평균은 10.04%다. 원자료의 `selected_GP` 행이다. 위 개발 회차의 ‘오류가 있는 프레임 수’와 단위가 다르다. | [검수 대조 원자료](../baselines/downstream_validation_20261202/reports/review_comparison.json) |
| 선별된 자료로 재학습한 결과는 어떠했나? | 12월 2일, 한 지도·한 학습 시드에서 6개 날씨와 24시간대를 같은 비중으로 평가했다. 흰색·노란색 차선 IoU는 r3 0.73514, 기존 자료만 재학습한 대조 0.74220, 새 자료를 무작위로 고른 r4 0.75233, GP 선별 0.75064였다. 이 실험의 전체 IoU에서는 무작위 선별이 가장 높았다. | [평가 설계와 기준 모델](../baselines/downstream_validation_20261202/results.json) · [동일 예산 7개 대조](../baselines/downstream_validation_20261202/tables/matched_results.csv) · [한계](../baselines/downstream_validation_20261202/CLAIMS.md) |
| 픽셀 단위 라벨을 만드는 데 얼마나 손이 가나? | Cityscapes 저자들은 여러 종류의 도시 객체를 정밀 표기하고 품질을 확인하는 데 한 장당 평균 1.5시간 이상이 걸렸다고 보고했다. CURVE의 시뮬레이터 차선 GT와 작업 범위가 달라 이 시간을 CURVE 장수에 곱할 근거는 없다. | [Cityscapes 원 논문, §2.2](https://www.cityscapes-dataset.com/wordpress/wp-content/data/cordts2016cityscapes.pdf#page=2) |

## 검수 챌린지와 연구 결과에 쓸 기존 자료

| 자료 | 사용할 수 있는 범위 |
|---|---|
| 첫 화면의 [m-v6 장면별 기록](../../sites/lanes-in-focus-ko/dist/cases.js)과 [예측 오버레이](../../sites/lanes-in-focus-ko/dist/assets/v6-r3/) | 같은 Site A의 흐린 날 13시와 01시를 설명용으로 골랐다. 기록의 `pair.v6` 기준 낮은 TP 4,250, FP 85, FN 1,054이고, 밤은 TP 586, FP 7, FN 4,737이다. 각 예측·정답 오버레이에서 RGB 원본과 다른 픽셀을 마스크로 삼아 교집합과 합집합을 세면 단일 프레임 차선 IoU는 각각 0.78864와 0.10994다. 환경별 성능은 데이터셋 구성을 마친 뒤 별도 평가한다. |
| [프레임 색인](../baselines/downstream_validation_20261202/frame_index.json)과 [이미지 원본](../baselines/downstream_validation_20261202/frames/) | 같은 지점에서 6개 날씨 × 2개 시각에 고정한 12장이다. 각 항목의 `files`에서 RGB, 차선 GT 마스크, r3/r4 예측 마스크 및 오버레이 경로를 얻는다. 장면별 IoU와 해시도 있다. 이 파일은 표시용이며 주행 동영상이나 학습 후보에서 실제 선별된 12장의 표본으로 해석할 수 없다. |
| [r4 ROS 시연 자료](../baselines/downstream_validation_20261202/videos/)와 [이전 영상 색인](../baselines/downstream_validation_20261202/existing_media_index.json) | r4 60초 영상은 정차 상태에서 환경을 바꿔 기록 상태 전이를 확인한 자료다. 연속 주행 영상은 별도 r3 기록이다. 두 영상은 같은 경로의 전후 비교 쌍으로 편집할 수 없다. |
| [12월 2일 실험 인계](../baselines/downstream_validation_20261202/PROJECT_PAGE_HANDOFF.md) · [초기 모델의 희소 환경 실험](../baselines/early_stage_selection_20261202/PROJECT_PAGE_HANDOFF.md) | 수치·그림·기존 영어 설명의 출처다. 희소 환경 실험은 별도 후보 풀과 모델을 사용했다. 새 결과가 들어오면 회차와 비교 대상을 명시해 추가한다. |
