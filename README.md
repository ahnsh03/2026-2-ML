# CURVE

**Curating Unlabeled Road Video to Enhance Lane Detection**

CURVE는 아직 라벨을 붙이지 않은 주행 영상에서 **모델이 차선을 놓치거나 잘못 인식했을 가능성이 높은 장면**을 골라 검수와 재학습에 활용하는 시스템입니다. 전방 카메라 영상과 모델의 예측을 함께 분석해, 한정된 시간에 어떤 장면부터 확인할지 정합니다.

[프로젝트 페이지](https://ahnsh03.github.io/2026-2-CURVE/showcase/)에서 직접 검수할 장면을 고르고, 같은 도로에서 재학습 전후의 차선 예측을 비교해 보세요.

| 전방 카메라 | 모델이 예측한 차선 | 검수 시 확인한 정답 |
|:---:|:---:|:---:|
| ![흐린 새벽에 전조등이 비추는 곡선 도로](sites/lanes-in-focus/dist/assets/review/cloudy-dawn/camera.webp) | ![왼쪽 차선 일부만 청록색으로 표시한 모델 예측](sites/lanes-in-focus/dist/assets/review/cloudy-dawn/prediction.webp) | ![도로 양쪽 경계와 점선을 청록색으로 표시한 정답](sites/lanes-in-focus/dist/assets/review/cloudy-dawn/reference.webp) |

흐린 새벽, 전조등에 차선이 선명하게 보이지만 모델은 대부분을 놓쳤습니다. CURVE는 오른쪽의 정답 마스크를 보기 전에 이 장면을 검수 대상으로 골랐습니다.

## 작동 방식

1. **차선 인식** — TwinLiteNet+가 전방 영상에서 흰색과 노란색 차선을 픽셀 단위로 찾습니다.
2. **품질 추정** — 화면을 9개 영역으로 나눠 밝기, 차선 예측 분포, 예측의 불확실성 등 28개 특징을 추출합니다. 기존에 라벨을 붙인 영상으로 학습한 가우시안 프로세스(GP)가 예측과 정답이 얼마나 겹칠지(차선 IoU)와 영역별 오류를 추정합니다.
3. **검수 장면 선별** — 주행 중에는 오류 징후가 이어지면 앞뒤 영상을 클립으로 저장합니다. 이미 수집한 영상에서는 검수할 수량에 맞춰 우선순위가 높은 프레임을 고릅니다.
4. **재학습과 평가** — 선별 목록을 확정한 뒤 정답 마스크를 연결합니다. 오프라인에서 차선 모델을 재학습하고, 학습에 쓰지 않은 도로에서 성능을 평가합니다. 다음 선별에는 갱신한 차선 모델의 출력에 맞춰 품질 추정기를 다시 학습합니다.

## MORAI 시뮬레이터 실험 결과

**정답 없이 차선 인식 품질을 얼마나 정확히 추정할까요?** 새로 수집한 주행 영상 40,937프레임에서 GP가 추정한 차선 IoU와 실제 IoU의 평균 절대오차는 **0.0623**이었습니다. IoU는 0부터 1까지의 값으로, 예측한 차선 영역과 정답이 완전히 겹치면 1입니다. [추정 모델별 오차](sites/lanes-in-focus/dist/results/quality-diagnostics.csv)

**같은 수의 프레임을 검수하면 오류를 얼마나 더 찾을 수 있을까요?** 후보 61,417장 중 각 방식으로 12,288장을 골랐습니다. CURVE는 주요 차선 오류가 있는 프레임을 **11,907장** 찾아냈습니다. 무작위 선별로 찾은 **4,827장**의 **2.47배**입니다. [회차별 검수 결과](sites/lanes-in-focus/dist/results/selection.csv)

**선별한 장면으로 학습하면 차선 인식이 개선될까요?** 별도의 전방 30 m 실험에서 두 방식 모두 같은 초기 모델에 매회 3,000장씩 총 9,000장을 추가해 재학습했습니다. 고정 시험 영상 2,160장에서 측정한 차선 IoU는 다음과 같습니다.

| 평가 조건 | 초기 모델 | 무작위 선별 후 | CURVE 선별 후 | 무작위 대비 차이 |
|---|---:|---:|---:|---:|
| 날씨 6종 × 시간대 3개 구간 평균 | 49.61% | 62.77% | 65.26% | **+2.49%p** |
| 초기 모델의 성능이 가장 낮았던 4개 조건 평균 | 28.64% | 47.81% | 53.01% | **+5.20%p** |

하위 4개 조건은 비 오는 밤, 눈 오는 밤, 폭풍이 부는 밤, 흐린 밤입니다. 초기 모델을 기준으로 이 네 조건을 고정해 비교했습니다. [환경별 IoU](sites/lanes-in-focus/dist/results/range30/fixed_test_18_environments.csv) · [실험 설계와 모델별 결과](docs/experiments/study-index/README.md)

## 주행 중 품질 모니터 실행

[개발 환경](docs/guides/개발환경.md)과 [MORAI 카메라 및 녹화 설정](docs/guides/온라인_녹화_실행.md)을 준비한 뒤 저장소 루트에서 실행합니다. RTX 40 시리즈는 아래 명령의 `rtx50`을 `rtx40`으로 바꿉니다.

```bash
docker compose --env-file config/local.env -f docker/compose.online.yaml --profile rtx50 --profile ros up -d
docker exec -it data-flywheel-monitor bash
```

ROS 컨테이너 안에서 관찰기를 시작합니다.

```bash
roslaunch ml_quality_monitor online.launch
```

브라우저에서 [모니터](http://localhost:8765)를 열면 차선 예측, 예상 IoU, 클립 저장 상태를 확인할 수 있습니다. 운전자가 직접 차량을 조작하며, 관찰기는 제어 명령을 보내지 않습니다. 저장한 클립은 검수 후 별도로 학습 데이터에 편입합니다.

## 개발 및 재현

| 작업 | 관련 자료 |
|---|---|
| 온라인 모델과 실험별 가중치 확인 | [모델과 검증 기록](models/README.md) · [실험 가중치 다운로드](docs/experiments/controlled-202612/README.md) |
| 품질 추정용 데이터 준비 | [데이터 등록과 정답 연결](docs/guides/데이터_등록과_특징정답.md) · [영역별 특징 추출](docs/guides/ROI와_특징추출.md) |
| 선별 기준과 재학습 과정 확인 | [검수 정책](docs/guides/환경군집과_검수정책.md) · [재학습과 모델 갱신](docs/guides/인지모델_재학습과_갱신판정.md) |
| 실험 재현과 결과 해석 | [실험 기록](docs/experiments/README.md) · [기술 문서](docs/README.md) |

<details>
<summary>기준 모델 M v6 추론 결과 시각화</summary>

이 예제는 비교용 초기 모델 M v6를 사용합니다. 온라인 관찰기는 누적 3회 재학습한 차선 모델과 그 출력에 맞춘 GP를 사용합니다.

```bash
git submodule update --init
cp -n config/local.env.example config/local.env
# config/local.env에 데이터, 체크포인트, 컨테이너 이미지 경로를 설정합니다.
scripts/run_container.sh python3 -m visualization.visualize_inference --split val --name m_v6_val
```

기본 출력 경로는 저장소 상위의 `outputs/inference_vis/m_v6_val/`입니다.

</details>

<details>
<summary>키보드로 전방 RGB 이미지 한 장씩 수집</summary>

MORAI Bridge와 같은 ROS1 master에 연결한 터미널에서 실행합니다. ROS1의 `rospy`, `sensor_msgs`, Python OpenCV와 NumPy가 필요합니다.

```bash
rostopic type /image_jpeg/compressed  # sensor_msgs/CompressedImage
python3 ros/src/data_collection/scripts/keyboard_camera_capture.py --condition clear_day
```

저장소의 ROS 컨테이너를 사용한다면 다음 명령으로 수집기를 실행합니다.

```bash
scripts/run_ros.sh exec python3 /ml/ros/src/data_collection/scripts/keyboard_camera_capture.py --condition clear_day
```

차량을 정차하고 날씨와 시각을 설정한 뒤 수집 터미널에서 **Space** 또는 **S**를 누르면 마지막으로 수신한 카메라 이미지를 재압축 없이 저장합니다. **Q** 또는 **Ctrl-C**로 종료합니다. 같은 프레임을 다시 저장하거나 2초 이상 새 수신이 없으면 저장을 거절합니다.

저장 위치는 `$ML_DATA_ROOT/rgb_samples/<조건>/`이며 환경 변수가 없으면 `~/rgb_samples/<조건>/`입니다. `--output`으로 상위 폴더, `--topic`으로 토픽, `--condition`으로 조건을 지정합니다. 이미지 옆 JSON에 조건, 해상도, 토픽, ROS 촬영 시각과 저장 시각을 기록합니다. 동기화된 정답 마스크는 별도로 수집합니다.

</details>
