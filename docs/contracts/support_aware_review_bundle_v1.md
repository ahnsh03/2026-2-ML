# 지원 오류를 구분하는 버전별 검수 번들 v1

형식 식별자는 `support-aware-review-bundle-1/2`다. v1은 원래 지원 오류 정의, v2는 명시적으로 해시 고정한 오류 표적 정의를 사용한다. 기존 `environment-quality-review-bundle-1/2`와 구분한다. 현재 채택은 [실행 포인터](../../models/online/current.json)와 날짜별 결과로 확인한다. 형식 구현·연구 후보·배포 채택은 별개다.

## 입력과 신원

- 고정 전방 카메라1280×720, `roi9-front-v1`, 동결 ROI 해시와 명시적인 특징 순서가 필요하다.
- Q 회귀와 오류 회귀는 서로 다른 특징 부분집합·RF/GP 계열을 사용할 수 있다. 입력 계산은 두 열 목록의 순서 보존 합집합을 한 번 추출한다. 같은 과제의 RF/GP는 같은 행과 열로 비교한다.
- 기존 환경 형식은 RGB 히스토그램400열+광도 요약8열이다. 새 `compact-RGB-appearance-1`은 RGB6/9/12열을4/6/8개 요약으로 만들어 고정 중심에 할당한다. 별도 `road_illumination6` 대조는 RGB10열로 도로 밝기 관계까지6개로 요약한다. 환경 형식·이름 있는 열 순서·정규화·중심·ROI와 해시를 확인하며 환경 입력을 Q/오류 모델에 모두 넣는다는 의미가 아니다.
- 번들은 체크포인트 SHA, 원래v6 SHA, 타깃 정책 SHA, adaptation run SHA와 선택한 `ema_state_dict`/`model_state_dict`를 묶는다. Q/오류 모델·Cal·정책·환경 파일과 모든 해시를 확인한다. 다른 버전은 같은 특징 수라도 혼용하지 않는다.
- 현재 빌더는 명시적인 재학습 인지 버전의 `model_state_dict` 팩을 받는다. 새 가중치에는 X/y·Q/오류 회귀·잔차·정책을 다시 만든다. RGB 환경 모델은 원본 RGB/역할/ROI가 동일하고 별도 검증됐을 때 재사용할 수 있다.

## 오프라인 목표

Q는 패딩을 제외한 white/yellow 차선 합집합 IoU다. union0은 미정의로 보존한다. stopline은 Q에 넣지 않지만 인지모델 유지 평가에는 포함한다.

인지 버전 사이 품질 유지 비교는 GT≥50픽셀의 동일 모집단도 함께 사용한다. GT가 없는 곳의 FP를 제거하면 Q가0에서 미정의로 바뀌므로, 정의 여부만으로 비교 분모가 바뀌지 않게 한다. 전체 정의된 Q 오차·빈GT FP 검수 결과는 그대로 별도 보고하며 품질 학습 표본을 이 조건으로 제거하지 않는다.

별도 오류 목표는 근거리 FN 또는 FP, 원거리 FN 또는 FP, 도로 밖 FP의3개 지시값이다. 패딩을 제외한 평가 격자640×360에서 GT≥50픽셀이고 recall<0.8이면 FN, 예측≥50픽셀이고 precision<0.8이면 FP다. 근거가 없는0을 안전/정상으로 읽지 않는다. 실제 무출력 FN과 GT가 없는 곳의 FP도 정의할 수 있다. 기준값과 가중치는 실험 전에 고정한 공학적 설정이다.

검수 가치는 `near + 0.25*far + 0.5*offroad_fp`이고 범위는0–1.75다. GP는 이항 지시값에 대한 Gaussian 회귀 근사이며 출력 점수는 보정된 실패 확률이 아니다. GP 선형 결합의 평균·잠재 공분산을 그대로 전파한다. 표시 유무의 GT와 ROI별 IoU는 온라인 입력에 요구하지 않는다.

v2는 `review_target_definition`과 그 해시로 실제 학습 목표를 고정한다. `coherent_contrast02_band16_r1`에서는 RGB/GT 대비 seed와16픽셀 row-band의 GT 연결 성분으로 FN 검수용 지지를 만든다. 이 마스크에는 인지 출력이 들어가지 않으며, precision/FP는 원래 모든 GT·예측을 유지한다. 원래 근거리GT≥50이나 남은 지지<50이면 FN은 미정이다. 알려진 FP가 없는 미정 표본을 정상/학습 음성으로 만들지 않는다. 이는 공학적 가시성 대리이고 사람 가시성 정답이 아니다. 원래 전체 Q 정의는 바꾸지 않는다. 허용된 정답 정의는 [registry](../../src/quality_estimation/review_target_registry.py)에서 정규 정의와 대조한다.

원거리만의 오류는 근거리·비도로 기준의 정상 대리 집계에 들어갈 수 있다. `conditional_iou`의 개별 근거리/비도로 guard에서는 far head를 직접 기록 요청에 넣지 않는다. 이 모드의 기록 점수와 위 가중 오류 가치 출력은 다른 값이다.

## 출력과 선별

| 필드 | 의미 |
|---|---|
| `estimated_iou` | 전체 Q 평균,0–1로 제한 |
| `interval90_lower/upper` | Cal 부호 잔차로 만든 명목90% 경험 구간; 환경별 포함률 보장은 없음 |
| `quality_predictive_scale` | Q-GP의 관측 표준편차 또는 RF의 단위 scale |
| `low_quality_probability` | 고정 Q0.7에 대한 경험적 Cal CDF 점수 |
| `error_task_scores` | 표시용으로0–1에 제한한3오류 회귀 점수; 이항 확률로 해석하지 않음 |
| `utility_raw_mean`, `utility_latent_sd` | 제한하지 않은 오류 GP/RF의 선형 검수 가치와 GP 잠재 SD; RF의 SD는0이며 가용성 필드로 구분 |
| `near_minus_far_error_score/latent_sd` | 근거리−원거리 오류 점수의 Gaussian 대비; 보정된 공간 실패 판정이 아님 |
| `review_score_is_probability` | `quality_probability` 모드에서만 true. `supported_utility`와 `conditional_iou`는 false |
| `review_threshold_used` | 환경별 Q 참조가 실제 점수에 쓰였는지 명시. 직접 오류 가치 모드에서는 false |
| `environment_cluster`, `environment_ood` | RGB 중심 군집과 저신뢰/거리 기반 감사 표시; OOD 보장 확률은 아님 |
| `expected_near_marking_score` | RGB 표시 맥락 분류 점수. 이 값만으로 무출력 후보를 제외하지 않음 |

## 간소 환경과 조건부 IoU 모드

`conditional_iou`는 GP 품질·오류 쌍과 `compact-RGB-appearance-1`만 허용한다. manifest의 `conditional_iou_file`과 그 해시가 필수이며 파일은 인지 신원·두 GP 해시·환경 manifest 해시·Cal 정상 표적 정의와 결합한다. 다른 모드에서 이 파일을 조용히 무시하지 않는다. [실험과 현재 채택 범위](../experiments/환경군집과_개별_IoU_기준_20261201.md)를 따른다.

환경은 원래 입력값으로 만든 요약을 같은 fitting 평균/scale로 표준화하고 동일한 최종 중심에 할당한다. OOD·지원 부족은 공통 참조로 간다. 군집은 영상 외관이며 시뮬레이터의 날씨나 시간을 입력받지 않는다. 새 형식의 `weather_tag_available`·`lighting_tag_available`·`expected_near_marking_available`는 false, 대응 태그/점수는−1이다.−1을 배열의 마지막 날씨/야간 항목으로 읽지 않는다.

| 추가 필드 | 의미 |
|---|---|
| `conditional_iou_enabled` | 조건부 전체 이미지 IoU 기준을 실제 적용함 |
| `effective_predicted_IoU_cutoff` | 이번 프레임에 적용한 **추정 IoU** 기준 |
| `IoU_reference_kind/grouping/group` | 이산/연속식·군집/밝기대/공통 구분과 실제 참조 그룹; 공통 대체에서는−1, 연속식의 이산 ID는 해석하지 않음 |
| `IoU_reference_used` | 지역/연속 기준을 사용했는지; false는 공통 대체 |
| `quality_below_cutoff`, `quality_gate_request` | 기준 미만과 지원/GP 보강 조건까지 통과한 요청을 구분 |
| `GP_guard_kind`, `GP_guard_request` | 전체 오류 가치, 근거리/도로 밖 개별 guard, 또는 명시적인 `none` 대조 |
| `GP_corroboration_required/request` | 낮은 IoU에 GP 오류 근거도 요구하는 후보의 설정과 근거 |
| `environment_kind/appearance` | 외관 형식과 고정된 외관 이름; 날씨 정답이 아님 |

점수는0.1 단위의 기준 대비 여유로 정규화하며 기록 경계1·이탈 경계0.9를 사용한다. 원래 오류 가치의0.612와 같은 단위가 아니다. 기본 후보는 IoU 부족분과 guard의 최대값, 보강 후보는 적당한 GP 오류 근거와 IoU 부족분의 최소값에 강한 guard를 결합한다. `guard_kind:none`은 품질 단독 대조로, 오류 GP는 진단이며 오류 보존은 별도 확인해야 한다. guard·지원 조건이 달라진 효과를 군집 효과라고 부르지 않는다.

`low_quality_probability`는 계속 고정0.7의 경험 점수다. 조건부 기록 판단에는 `review_score`와 실제 적용한 기준을 사용한다. GP의 관측 SD를 이 점수에 임의로 더하지 않는다. 독립 GT 탐색은 품질 GP의 잠재 공분산과 별도 정보량/예산을 사용하며 기본OFF다. 모델을 바꾸면 Cal·기록 기준·정보량 기준을 같은 버전에 다시 묶는다. [새 빌더](../../scripts/experiments/compact_environment_20261201/build_iou_bundle.py)는 이 세 파일을 함께 만들며 기존 raw-utility 보정기는 새 모드를 거부한다.

선별은 닫힌 전체 버퍼에서 수행하며 미니배치마다 예산/순위를 재정의하지 않는다. 오류 가치 우선, 환경 예약, 정보 검수, 무작위 감사를 구분한다. 조건부 분산 검수는 먼저 고른 프레임에 대해 추가 라벨을 관측한다고 가정한 공분산 감소로 중복을 줄인다. 실제 라벨값이나 온라인 ROI IoU를 읽지 않는다. 후보의 조건부 포함 확률은 각 선택 단계의 값이며 전체 모집단의 무조건 확률을 뜻하지 않는다.

## 실행·GT 연결·인계

[빌더](../../scripts/experiments/scene_cycle_20261128/build_support_bundle.py)는 새 출력 폴더에만 쓰고 완성된 후보를 덮어쓰지 않는다. [RGB 재생](../../src/quality_estimation/infer_versioned_review.py)은 GT 없이 입력→특징→추정→고정 예산 후보를 만든다. [GT 연결](../../src/quality_estimation/join_spatial_gt.py)은 이후 원본 RGB/Semantic 바이트·픽셀·버전·ROI·팩 신원을 검사하고 `supported_error_targets`를 추가한다. 확인·보정·개발 역할은 해당 주기에서 학습 편입을 차단하며 `admission_approved=False`를 유지한다.

[인계 패키저](../../scripts/package_environment_release.py)는 코드·상위 모델 코드·인지/검수 아티팩트·RGB예제를 묶으며 원본GT 이미지를 포함하지 않는다. [독립 실행 검사](../../scripts/verify_environment_release_runtime.py)는 배포 볼륨만 마운트하여40프로파일 CPU/50프로파일 실제GPU를 비교한다. 충분한 검수 예산을 지정하면 정보/무작위 슬롯도 검사할 수 있다. 실제40시리즈 GPU는 별도 장비 검증이 필요하다. 이 실행 검사는 온라인 ROS 연결이나 오프라인 채택을 승인하지 않는다.
