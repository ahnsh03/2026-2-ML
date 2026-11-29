# 개발 환경과 현재 버전 쌍 재생

현재 실행은 **final-cycle-20261129**, 인지 **m-v6-r2-20261128**, Q **GP49**, 오류 **RF49**다. 새 검수 번들 채택. 입력 순서·버전의 정본은 [실행 manifest](../../../models/online/current.json)와 그 번들이다. [11월29일 최종 결과](../../baselines/final_cycle_20261129/README.md) 실제5070Ti/26R1 ROS·녹화·동일 batch 재생과50환경 CPU460검사를 확인했다.40/50프로필은 계속 분리하며40실물 GPU는 팀원이 검증한다.


현재 시뮬레이터는26R1이며, **5070Ti용 rtx50과40계열용 rtx40을 분리**한다. 원본 D 자료는 읽고 큰 캐시·학습·수집 출력은 외부 실험 볼륨에 쓴다. 이번 작업은 E 드라이브를 사용한다. 개인 경로·이미지 이름은 Git에서 제외한 `config/local.env`에 설정한다.

## 세 가지 실행 환경

| 환경 | 정의와 확인 범위 |
|---|---|
| rtx40 | [Dockerfile](../../../docker/perception/Dockerfile.rtx40), Torch2.1.2/cu118와 [기존 패키지](../../../config/requirements-quality.txt). 여기서는CPU 재생/테스트를 확인하며 실제40GPU는 팀원 PC에서 확인한다. |
| rtx50 | [Dockerfile](../../../docker/perception/Dockerfile.rtx50), Torch2.7.1/cu128와 [고정 패키지](../../../docker/perception/requirements-rtx50.txt).5070Ti의 실제 추론·역전파·24k 학습을 사용한다. |
| CPU 연구 | Python3.12.13과 [고정 의존성](../../../config/requirements-spatial-study.txt). GP/RF·공식 Faiss1.16 e-means와 과학 그림을 실행한다. Torch 영상 학습은 GPU 이미지에서, 선택적인 BoTorch 탐색은 아래50이미지 CPU 경로에서 실행한다. |

Torch2.1.2/cu118의5070Ti kernel 오류 때문에50 이미지를 분리했다.40환경을 업그레이드하거나 동일 이미지 이름으로 덮어쓰지 않는다. [PyTorch2.7 Blackwell 지원](https://pytorch.org/blog/pytorch-2-7/)과 [당시 실측](../../experiments/ROI9_GP와_26R1_검증_20261126.md#7-rtx4050과-26r1-인수-범위)을 따른다.

```bash
git submodule update --init
cp config/local.env.example config/local.env
scripts/build_perception_image.sh rtx50
#40GPU 팀원은 rtx40으로 빌드한다.
ML_GPU_PROFILE=rtx50 scripts/run_container.sh python3 -m visualization.visualize_inference --help
```

`PERCEPTION_DATA`, `PERCEPTION_CKPT_ROOT`, `ML_OUTPUT_ROOT`, 프로필별 이미지 이름을 설정한다. 명시한 `ML_GPU_PROFILE`은local.env보다 우선하며 auto는8.9→40,12.*→50으로 고른다.50에서는 이전 `PERCEPTION_IMAGE` fallback을 재사용하지 않는다. 표준 runner의 코드/데이터/체크포인트는 읽기 전용, 출력만 쓰기 가능하다. [설정 예시](../../../config/local.env.example)

CPU 연구 환경은 별도로 준비한다. 아래 명령은Python3.12가 설치된 상태에서 실행한다. 기존40/50 이미지에 Faiss를 추가할 필요는 없다.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r config/requirements-spatial-study.txt
PYTHONPATH=src:ros/src/data_collection/src .venv/bin/python -c 'import faiss; from faiss.contrib.e_means import NumpyEmeans; print(faiss.__version__)'
```

[별도 CPU 의존성 목록](../../../docker/research/requirements-cpu.txt)도 같은 주요 버전을 사용한다. `.venv/`는 Git에서 제외한다. CPU 연구 환경에는 Torch가 없을 수 있으므로 전체 영상/학습 테스트를 이 환경에서 실행하지 않는다.

### 선택적인 공식 BoTorch 대조

11월28일 BO 비교는50이미지의 Torch2.7.1에서 **CPU로** 실행했다. [보충 의존성](../../../config/requirements-bo-study.txt)은 BoTorch0.18.1/GPyTorch1.15.2와 실제 사용한 보조 패키지를 고정한다.50의 기존 NumPy/SciPy/Torch를 바꾸지 않고 별도 실험 볼륨에 설치한다.40이미지는 그대로 유지하며 추론에는 이 패키지를 요구하지 않는다.

```bash
# BO_DEPS는 비어 있는 로컬 실험 디렉터리의 절대경로다.
docker run --rm -v "$PWD:/repo:ro" -v "$BO_DEPS:/bo-deps" \
  ml-perception:rtx50-cu128 python -m pip install --no-cache-dir --no-deps \
  --target /bo-deps -r /repo/config/requirements-bo-study.txt
```

연구 명령도 같은50이미지에서 `PYTHONPATH=/bo-deps:/repo/src:/repo/ros/src/data_collection/src`로 실행한다. GPU를 요구하지 않는다. BO를 제외한 후속 적합은 CPU 연구 환경의 `fit_review_models.py --search-methods random`으로 실행할 수 있다. 온라인 품질 GP와 BO의 설정 손실 대리 GP는 서로 다른 모델이다.

## 현재 Q·환경 번들

현재 [지원 오류 번들 계약](../../contracts/support_aware_review_bundle_v1.md)은 Q GP49/오류 RF49·RGB 환경·Cal·정책을 같은 인지 신원에 묶는다. [최종 근거](../../baselines/final_cycle_20261129/README.md)와 [현재 manifest](../../../models/online/current.json)를 따른다. 이전 상세 설명은 [가이드 보존본](../guides_20261129_before_final/개발환경.md)에 있다.

GP/RF와 RGB 분류기는 NPZ로 내보내40/50에서 pickle 없이 읽는다. 추론에서 Faiss를 실행하지 않고 고정 중심의 최근접 배정을 쓴다. 기존 joblib 모델을 다른 scikit-learn 버전에서 직접 읽지 않는다. 인지 가중치가 바뀌면 새X/y·품질모델·Cal/정책을 다시 만들고 다른 신원 조합은 거부한다.

```bash
PYTHONPATH=src:ros/src/data_collection/src python3 -m quality_estimation.infer_versioned_review \
  --bundle "$REVIEW_BUNDLE" --adaptation-run "$PERCEPTION_RUN" \
  --manifest "$RGB_MANIFEST" --data-root "$RGB_ROOT" \
  --output "$NEW_OUTPUT" --device cuda --batch-size 4 --budget 8
```

기준 v6는 `--adaptation-run` 대신 정확한 `--checkpoint`를 전달한다. 출력은GT 없는 특징·예측·선택 목록과 버전/입력 해시다. `join_spatial_gt`로 나중에 GT를 연결해도 Dev/Cal/확인의 학습 금지 역할은 유지한다. 이 CLI는 오프라인 버퍼 재생이다. 실제 ROS 수신·상주 추론은 [shadow 명령](../../guides/shadow_실행.md)을 사용하며 자동 학습 편입은 별도다.

<a id="팀원에게-독립-추론-묶음-전달"></a>

## 독립 추론 인계

현재 형식의 [패키징](../../../scripts/package_environment_release.py)은 커밋한 코드·독립 TwinLiteNet+ checkout·정확한 인지 계보·Q/환경 번들과 RGB 예시를 묶는다. 인지 버전 신원을 유지하기 위해 필요하면 학습 목록/원장 메타데이터도 그대로 포함하며 GT 원본 이미지는 포함하지 않는다. 이 묶음은 실험 볼륨의 연구팀 인계물이고 공개 Git 근거와 구분한다. [표준 라이브러리 검증기](../../../scripts/verify_environment_release.py)와 패키지 README를 따른다.

실제 독립 실행은 원래 작업공간·D/E 원본을 마운트하지 않고 인계 폴더 하나와 빈 결과 폴더만 연결하여 확인한다.40CPU/50GPU의 예측·군집·선택과 버전 거부를 비교한다. 검증 수치는 최종 실험 영수증에 기록하며 파일 검증만으로 실제 추론·채택을 대신하지 않는다.

11월28일 r2의 [48장 standalone 영수증](../../baselines/scene_cycle_20261128/confirmation/reports/standalone_runtime.json)은40프로필 CPU/실제50GPU의 최대 Q 차이2.98e−6, 같은24장·순서를 기록한다. [전체590장 RGB 재생](../../baselines/scene_cycle_20261128/confirmation/reports/actual_rgb_runtime.json)도 같은59장·순서와 사후 원본GT를 확인했다. 해당 묶음 생성 당시 상태는 offline_accepted_live_shadow_pending이었다. 이후 [ROS 실제 주행 검증](../../experiments/대비특징_검수와_shadow_20261129.md)을 완료했다. 실제40GPU·긴 연속 주행/재연결·자동 학습 편입은 후속이다.

기존 `team_inference_release_v2`와28+31공간 진단 번들은 이전 실험용이다. 당시 파일·명령·검증은 [환경 가이드 원문](../guides_20261127/개발환경.md), [이전 인계](../../baselines/roi9_gp_20261126/inference_release_verification.json)에 보존했다. 새Q·환경 번들을 이전 spatial_bundle 명령으로 열지 않는다.

## 26R1 수집과 검증

[통신 프로파일](../../../config/morai/README.md)과 [버전 정의](../../../config/simulator_release_profiles.json)를 따른다.26R1 UDP payload27/전체59바이트, 이전은23/55이며 wheel필드와 조향 부호가 다르다. 내부 steering rad의 정규화 후26R1에서 한 번 부호를 반전한다. Windows UDP/native 저속 수집은 실제 상태·4채널 해시·복원을 검증한다. 카메라 ROS 토픽→상주 추론·선별의 짧은 실제 주행은 확인했다. 차량 제어 ROS 이식과 종단 노출 시각 보장은 별도다.

외부 proto는 로컬에서 제공하고 Git에 복사하지 않는다. 수집ROS 이미지와 인지GPU 이미지는 별도다. [현재 실험 순서](../../../scripts/experiments/scene_cycle_20261128/README.md)와 [데이터 역할](../../guides/데이터_등록과_특징정답.md)을 먼저 읽는다. 카메라 노출 시각이 없는 자료는 RGB/GT 경계 정합 증거와 시간동기화 보장을 구분한다.

전체 회귀 테스트는 두 인지 이미지의CPU에서 `python -m unittest discover -s tests`로 실행한다. 당시 [331개 검사](../../baselines/scene_cycle_20261128/confirmation/reports/code_validation.json)를 보존했고 이전353개는 두 이미지에서 통과했고, 이번460개는50환경 CPU에서 통과했다. 이전275/282개 영수증과 당시 설정은 [오전 원문](../guides_20261128_early/개발환경.md)에 보존했다. 실제50GPU의 ROS 측정은 최신 실험에 있고40실기 GPU는 아직 미검증이다.


마지막 UDP Park 패킷 뒤 SDK 모드를 복원해야 한다. [종료 순서와 수동 관측/복원 CLI](../../../scripts/experiments/scene_cycle_20261128/README.md#26r1-수집-종료-순서)를 따른다. 이번 확인 종료 후 Keyboard/Park·정지·정상 창과 최초 cohort pose 오차0.003m 이내를 다시 확인했다.
