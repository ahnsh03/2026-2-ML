# 환경 군집과 RF 다양성 선별 — 장원태

발표용 그림과 원본 집계 근거를 저장소에서 함께 볼 수 있도록 정리했다. **과거 r2 native 자료의 개발 334장·기존 확인 590장으로 수행한 연구 진단**이다. 최신 JPEG90 배포 성능이나 새 독립 시험 결과가 아니며, 운영 모델·정책은 변경하지 않았다.

## 발표에 사용할 그림

| 자료 | e-means | KMeans |
|---|---|---|
| 전체 16개 군집 대표 영상 | [대표 영상 보드](figures/presentation/emeans_overview.png) | [대표 영상 보드](figures/presentation/kmeans_overview.png) |
| 군집 안의 실제 영상 3장씩 | [1](figures/presentation/emeans_examples_01.png) · [2](figures/presentation/emeans_examples_02.png) · [3](figures/presentation/emeans_examples_03.png) · [4](figures/presentation/emeans_examples_04.png) | [1](figures/presentation/kmeans_examples_01.png) · [2](figures/presentation/kmeans_examples_02.png) · [3](figures/presentation/kmeans_examples_03.png) · [4](figures/presentation/kmeans_examples_04.png) |
| 전체 날씨·시각 구성 | [PNG](figures/presentation/emeans_composition.png) · [SVG](figures/presentation/emeans_composition.svg) | [PNG](figures/presentation/kmeans_composition.png) · [SVG](figures/presentation/kmeans_composition.svg) |
| 특징 공간의 2D 표현 | [PNG](figures/presentation/emeans_feature_space.png) · [SVG](figures/presentation/emeans_feature_space.svg) | [PNG](figures/presentation/kmeans_feature_space.png) · [SVG](figures/presentation/kmeans_feature_space.svg) |

모든 발표 그림은 16:9다. **대표 영상 보드 → 전체 날씨·시각 구성도** 순서로 설명하면 된다. 대표 사진과 원래 군집 배정은 바꾸지 않았고, 군집 중심까지의 거리순으로 선택한 실제 RGB를 사용했다. 사진의 밝기·색을 보정하거나 잘라내지 않았다.

![e-means 전체 대표 영상](figures/presentation/emeans_overview.png)

사진 아래 비율은 **그 군집 전체의 날씨 구성비**다. 모델 정확도가 아니다. 섞인 군집도 `Mixed`로 표시했다. `photo12`에 감독학습 날씨·표시 유무 확률이 포함되므로 비지도 날씨 발견을 주장하지 않는다.

PCA는 학습 표현에서만 적합했다. 원래 고차원 군집 배정을 그대로 색으로 표시하며, 점을 이동하거나 2D에서 다시 군집화하지 않았다. 첫 두 성분은 학습 분산의 약 42.2%를 보존하므로, 이 투영만으로 군집의 좋고 나쁨을 판단하지 않는다.

## RF 다양성 선별 결과

같은 RF 점수와 총예산을 유지하고, 감사 몫을 제외한 우선선별 슬롯의 20%를 RF 상위 후보 안에서 덜 선택된 군집에 배분했다. 5/10/20% 예산을 고정해 비교했으며 주비교는 10%다.

| 방법 | 590장 중 검수 장수 | 근거리 오류 발견 | 포함된 날씨·시각 조합 |
|---|---:|---:|---:|
| RF 단독 | 59 | 51.33 | 9.00 |
| RF + e-means 다양성 | 59 | 46.67 | 15.00 |
| RF + KMeans 다양성 | 59 | 46.67 | 15.00 |

수치는 3시드 평균이다. **환경 다양성은 늘었지만 근거리 오류 발견은 줄었다.** 개발 334장에서도 근거리 오류 발견이 감소했으며, 일관된 검수 성능 개선이나 e-means 우세를 주장하지 않는다. 도로별 가중 검수 지표와 다른 예산의 결과도 함께 보존했다.

![선별 비교](figures/policy_comparison.png)

## 전체 근거와 재현

- [핵심 해석](FINDINGS.txt) · [실행 보고서](REPORT.txt) · [동결 프로토콜](protocol.json)
- [모든 검수 예산 비교](policy_comparison.csv) · [정량 군집 지표](cluster_metrics.csv) · [전체 군집별 날씨·시간 분포](cluster_distributions.csv)
- [대표 영상 ID·원본 해시](representatives.csv) · [학습 자료에서 만든 군집별 날씨 매핑](fit_weather_mapping.csv)
- [원래 검증용 대표 이미지 묶음](figures/representatives) · [발표 그림 출처·PCA 정보](presentation_provenance.json)
- [예산·후보 범위·기준 재현 검증](VERIFICATION.json) · [원본/게시 파일 해시](publication_manifest.json)

출력은 e-means·KMeans 각각 48개 대표 패널이며, 두 방법이 공유한 영상 때문에 고유 RGB 원본은 59장이다. 원본 파일 및 디코딩 RGB 픽셀 해시를 검증했다. 대표 이미지 몇 장은 설명용이고 전체 분포와 지표를 대신하지 않는다.

원본 RGB/GT 전체, 학습 모델과 프레임별 예측 팩은 외부 실험 볼륨에 유지한다. 이 디렉터리에는 파생된 발표 그림과 소형 집계만 포함한다. 게시 JSON/text의 개인 경로는 별칭으로 바꾸었으며, 원본과 게시본 해시는 구분한다.

RF 연구 자료 준비는 [환경 입력 대조 실행법](../environment_input_ablation_20261129/RESULTS.txt)을 따른다. `RF_STUDY`는 앞선 RF 실험 원본이며, `RGB_ROOT`와 `RGB_MANIFEST`는 복사·검증한 590장 RGB 저장소와 RGB-only 목록이다. 출력 디렉터리는 새 경로를 사용한다.

```bash
PYTHONPATH=src python3 scripts/run_environment_diversity_study.py \
  --rf-study "$RF_STUDY" --rgb-root "$RGB_ROOT" \
  --rgb-manifest "$RGB_MANIFEST" --output "$NEW_STUDY"

PYTHONPATH=src python3 scripts/render_cluster_presentation.py \
  --study "$NEW_STUDY" --rf-study "$RF_STUDY" \
  --rgb-root "$RGB_ROOT" --output "$NEW_PRESENTATION"
```

같은 지도·상관된 프레임, 이미 조회한 평가 자료와 3시드 반복의 한계를 유지한다. 새 도로 일반화·재학습 향상·운영 정책 채택의 근거로 확대하지 않는다.
