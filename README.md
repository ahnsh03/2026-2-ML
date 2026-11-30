# 기계학습 기반 인지 품질 추정을 통한 딥러닝 인지모델 개선 데이터 플라이휠 구축

인하대 스마트모빌리티공학과 · 2026학년도 2학기

기계학습·캡스톤디자인은 개발 결과를 공유하는 통합 프로젝트다.
기계학습 팀원은 안승현·손재호·장원태, 캡스톤 팀원은 안승현·장원태다.
이 저장소는 공통 코드·개발 환경·설계·입출력 규약·베이스라인을 관리한다.

[영어 프로젝트 페이지 · Lanes in Focus](https://lanes-in-focus-inha.minicargo4.chatgpt.site) · [사이트 소스](sites/lanes-in-focus/README.md)

## 목표와 현재 상태

**11월30일 갱신: 인지 `m-v6-r3-20261130`, 품질 GP49·검수 GP69,9영역을 기본으로 채택했다.** 최근 Dev1,152장에서 후보·특징·정책을 정한 뒤 새576장 확인 전에 동결했다. [결과와 한계](docs/experiments/GP_기본검수와_이벤트로깅_20261130.md) · [수치·그림·GT 사례](docs/baselines/gp_event_20261130/START_HERE.md) · [실행 안내](docs/guides/온라인_녹화_실행.md)

새 동일지도 확인에서 차선 IoU 도로 평균은 **0.6872→0.7418**, 근거리 오류 장면 비율은 **55.21%→28.47%**였다. 전체 화면 IoU를 추정하는 GP의 도로 평균 MAE는 **0.03915**였다. GP 검수의10% 예산 가중 오류 회수는18.45%, 무작위 평균10.16%다. 이 비율은 선별 정밀도나 온라인 녹화율이 아니다. GP 선별 재학습이 무작위보다 우수하다는 결과는 얻지 못했으며, Dev에서 고른 무작위 선별 자식을 인지 버전으로 채택했다.

같은 학습 예산으로 기존 누적 데이터만 재학습한 보조 대조도 IoU **0.7411**이었다. 따라서 추가 3,072장의 순수 이득은 아직 입증되지 않았다. 현재 버전은 최신 Dev의 개선·근거리 보존 기준으로 선택했고, 새 확인 결과를 보고 보조 대조로 교체하지 않았다.

수동 휠 주행용 ROS 관찰기는 차량을 제어하지 않는다. 기본 모드에서는 평상시 RGB를 RAM에 두고 검수 구간에서만 원본 JPEG를 기록한다. GT 탐색 녹화는 별도 선택 기능이며 불확실성이 높다는 이유로 실패라고 부르지 않는다. 실제 온라인 검증·영상은 같은 날짜 실험 기록에서 확인한다. 실제 사람이 휠을 조작한 시험과40계열 실기는 별도 확인 범위다.

**11월30일 후속 검수 실험:** Capture Mode의 새 위치480장에서 환경별 임계·성분 GP의 추가 선별 이득을 확인하지 못해 현행 배포를 유지했다. 야간 대리 표적 음성212장 중42장은 실제 IoU<0.7이었다. 가시성 대리 정답의 모호함과 FP 지원 부족도 확인했다. [후속 결과·그림·운영 결정](docs/baselines/visibility_policy_20261130/START_HERE.md)을 기존 인지모델 개선 결과와 구분해 본다.

**간소 환경군집 후속 결과:** RGB4와3~5군집·개별 추정IoU 기준을 오프라인/온라인 공통 구현으로 비교했다. 두 차례 새960장 확인에서는 추가 이득을 입증하지 못해 기존 op2를 유지한다. 야간0.5 기준도 실제 근거리 오류를 놓쳐 채택하지 않았다. [새 집계·실제 사례·군집 구성·미채택 근거](docs/baselines/compact_environment_20261201/START_HERE.md)를 기존 인지모델 개선 성과와 구분한다.

기계학습·캡스톤은 RGB/인지 출력→품질·검수→원본 clip→GT 연결→재학습→새 확인→버전 갱신을 공유한다. 자동 학습 편입은 하지 않는다. 내부 마감12/4, 영어8분 발표12/9, 영어 public 페이지12/13이다.

## 저장소 구성

```text
docs/        guides · experiments · archive · baselines · contracts
config/      환경변수 예시·데이터 정책·센서·BEV 설정
docker/      수집 컨테이너 정의
tests/       데이터·모델 신원·학습/평가 누수·경보·선별의 회귀 검증
ros/         데이터 수집·UDP 브리지·메시지 서브모듈
scripts/     컨테이너 실행·동기화·감사·선별·가공
src/         모델 로더·기하 처리·시각화·품질 특징/정답·회귀·선별
third_party/ TwinLiteNet+ 서브모듈
```

## 준비된 환경에서 수동 주행 관찰 시작

호스트에서 `docker exec -it ml-quality-ros bash`로 컨테이너에 들어간 뒤 실행한다.

```bash
roslaunch ml_quality_monitor online.launch
```

브라우저 `http://localhost:8765`에서 IoU 추정·기록 상태를 확인한다. 사용자가 휠과 브레이크로 운전하며 관찰기는 차량 명령을 보내지 않는다. 첫40/50환경 준비·카메라 연결·출력 볼륨은 [실행 가이드](docs/guides/온라인_녹화_실행.md)를 따른다.

## 빠른 시작 — M v6 추론 결과 시각화

이 대조용 추론·시각화 명령의 기본값은 원래 M v6다. 현행 개발 인지는 [models](models/README.md)의 검증된 배포 모델을 기본으로 해석한다. 재학습/개인 전체 ledger를 사용할 때에는 `ML_ACTIVE_PERCEPTION_RUN` 또는 명시적인 `--adaptation-run`과 해당 버전 품질 번들을 함께 사용한다. [현재 버전 검사](src/quality_estimation/active_perception.py)는 등록된 가중치·계보를 확인한다. X/y 생성·회귀 학습·RGB 단독 품질 추론 CLI도 사용할 수 있다.

```bash
git submodule update --init
cp config/local.env.example config/local.env
# local.env에 자기 환경의 데이터·체크포인트·이미지를 설정한다.
scripts/run_container.sh python3 -m visualization.visualize_inference --split val --name m_v6_val
```

결과는 기본적으로 레포 상위 `outputs/inference_vis/<name>/`에 생성된다.
데이터·가중치·외부 제공 proto의 준비 조건과 수집 명령은 [개발 환경](docs/guides/개발환경.md)을 따른다.
이 코드는 다른 프로젝트 저장소를 import하거나 경유하지 않는다.

## 키보드로 전방 RGB 한 장씩 수집

MORAI Bridge가 연결된 ROS1 환경에서 `/image_jpeg/compressed`를 구독해 카메라
이미지만 저장한다. 시뮬레이터 UI는 포함되지 않으며, 수신 JPEG/PNG 바이트를 재압축 없이 저장한다.
기존 ROS master와 브리지를 실행해 둔 상태에서 같은 master에 연결된 터미널로 실행한다.

```bash
rostopic type /image_jpeg/compressed  # sensor_msgs/CompressedImage인지 확인
python3 ros/src/data_collection/scripts/keyboard_camera_capture.py --condition clear_day
```

수집 터미널을 클릭하고 **Space 또는 S**를 누르면 최신 수신 프레임 한 장을 저장한다.
Enter는 필요 없다. **Q 또는 Ctrl-C**로 종료한다. 전역 단축키가 아니므로 MORAI 창에
포커스가 있으면 저장되지 않는다. 차량을 정차하고 날씨·시각을 설정한 뒤 수집한다.
누른 시점의 최신 수신 프레임을 저장하며, 시뮬레이터에 새 촬영을 요청하는 기능은 아니다.

기본 저장 위치는 `$ML_DATA_ROOT/rgb_samples/<조건>/`이며, 변수가 없으면
`~/rgb_samples/<조건>/`이다. `--output`으로 상위 폴더, `--topic`으로 토픽을
변경할 수 있다. `--condition night`, `--condition fog` 등으로 재실행하면 조건을 구분한다.
이미지 옆 JSON에는 조건, 해상도, 토픽, ROS 촬영 시각과 저장 시각을 기록한다.
2초 이상 새 수신이 없거나 동일 수신 프레임을 다시 저장하려 하면 저장을 거절한다.
이 검사는 로컬 수신 시각 기준이며 브리지의 전송 지연이나 반복 송신까지 판별하지는 않는다.

이 레포의 ROS 컨테이너를 이미 사용하는 경우:

```bash
scripts/run_ros.sh exec python3 /ml/ros/src/data_collection/scripts/keyboard_camera_capture.py --condition clear_day
```

필요 패키지는 ROS1 `rospy`, `sensor_msgs`, Python OpenCV와 NumPy다.
이미지는 RGB 특징 계산 검증용이며, 동기화된 Semantic GT 수집은 별도다.

## 현재9영역 품질 파이프라인

버전별 X/y 생성, GP/RF 적합, RGB 단독 검수와 사후 GT 연결은 [데이터·특징·정답 가이드](docs/guides/데이터_등록과_특징정답.md)와 [표시 가용성·누적 갱신 재현](scripts/experiments/scene_cycle_20261128/README.md)을 따른다. [직전 주기 재현](scripts/experiments/environment_cycle_20261127/README.md)은 보존한다. 특징 순서는 각 번들 manifest가 정본이다. 현재 Q49/오류69열의 모델 입력 합집합은69열이며 환경 모듈까지 포함한 원천 추출 합집합은471열이다. 이전 f0/f1과 인지 신원·목표·정책을 섞지 않는다.

모델·RGB예제를 포함한 로컬 배포 묶음을 `ML_RELEASE_ROOT`로 지정하면 먼저 아래 검증을 실행할 수 있다. 연구 후보 묶음의 정상 실행은 채택 통과와 다르다.

```bash
python3 scripts/verify_environment_release.py --root "$ML_RELEASE_ROOT"
```

초기 `build_dataset` CLI와 X/y 설계는 [이력](docs/archive/X_y_데이터셋.md)으로 보존한다. 현재9영역 번들의 시작점으로 사용하지 않는다.

## 문서와 데이터 관리

- 공통 설계·평가·역할·개발 방법은 이 저장소의 `docs/`에 둔다. 미확정 설계와 측정된 결과를 구분한다.
- 강의 원문·개인 분석·과목별 발표 준비는 저장소 밖 로컬 워크스페이스에서 관리한다.
  팀 개발에 필요한 결론은 공통 문서에 반영해 로컬 자료 없이도 읽을 수 있게 한다.
- 원본 데이터·전체 실험 영상·마스크·feature·전체 학습 원장은 Git에 올리지 않는다. 공개 근거에는 집계 결과·검수한 사례 그림·발표용 영상 발췌와 해시를 포함한다. 사용자가11월28일 명시한 [검증된 배포 인지 가중치](models/README.md)는 버전·해시를 고정해 예외로 포함한다.
- 개인 경로와 컨테이너 이미지 이름은 Git에서 제외한 `config/local.env`에 기록한다.
- 코드 출처·revision과 공개 가능한 재현 근거는 [이관 기록](docs/archive/외부코드_선별.md)에 남긴다.
