# 기계학습 기반 인지 품질 추정을 통한 딥러닝 인지모델 개선 데이터 플라이휠 구축

인하대 스마트모빌리티공학과 · 2026학년도 2학기

기계학습·캡스톤디자인은 개발 결과를 공유하는 통합 프로젝트다.
기계학습 팀원은 안승현·장원태·손재호, 캡스톤 팀원은 안승현·장원태다.
이 저장소는 공통 코드·개발 환경·설계·입출력 규약·베이스라인을 관리한다.

**CURVE 프로젝트 페이지** · [연구 질문과 제작 순서](docs/project-page/README.md) · [주장별 실험 근거](docs/project-page/evidence.md)

- **CURVE Showcase**는 같은 주행 장면에서 모델별 차선 예측을 겹쳐 보며 비교하는 프로젝트의 기본 페이지다. [프로젝트 메인](https://ahnsh03.github.io/2026-2-ML/showcase/) · [인지 결과 비교](https://ahnsh03.github.io/2026-2-ML/showcase/#frames) · [편집 디렉터리](sites/lanes-in-focus/)
- **CURVE Paper**는 연구 질문, 방법, 실험 결과를 순서대로 읽는 논문형 버전이다. [페이지 열기](https://ahnsh03.github.io/2026-2-ML/paper/) · [편집 디렉터리](sites/curve/)

[이전 한국어 r4 기록](sites/lanes-in-focus-ko/)

## 검수와 재학습 결과

MORAI 전체 프레임 검수 실험에서 후보 61,417장 중 방법별로 12,288장을 검수했다. 중요 차선 오류가 있던 프레임은 CURVE 11,907장, 무작위 4,827장으로 **2.47배**였다. 별도 30 m 실험에서 방법별로 3,000장씩 3회 추가 학습한 뒤 고정 시험 2,160장의 평균 차선 IoU 격차는 18개 환경 전체에서 **+2.49%p**, 초기 모델의 하위 4개 환경에서 **+5.20%p**였다. [데이터셋별 결과와 100장당 검수 정밀도 그림](docs/experiments/study-index/README.md)

별도 품질 추정 비교에서 새 주행 40,937프레임의 차선 IoU 추정 MAE는 GP 0.0623, RF 0.0707, OLS 0.0875였다. [추정 오차 원표](sites/curve/dist/results/independent/quality-diagnostics.csv)

## 12월 9일 발표 · 12월 8일 확정 결과

새 수집 두 묶음 40,937장에서 m-v6의 프레임별 차선 IoU 추정 MAE는 **GP 0.0623**, RF 0.0707, OLS 0.0875였다. 평가 대상 도로와 분리한 기존 라벨로 추정기를 학습했고 새 후보에는 RGB와 모델 출력만 사용했다. 세 묶음에서 방식마다 12,288장씩 검수했을 때 GP는 중요 오류 11,907장, 무작위는 4,827장을 찾았다. 독립 재학습의 평균 시험 IoU는 RF 67.07%, GP 66.93%, OLS 66.94%, 무작위 64.82%였다. [영문 웹사이트](https://ahnsh03.github.io/2026-2-ML/paper/#quality) · [영어 8분 발표와 PPT](docs/project-page/final-presentation.md) · [실험·가중치 다운로드](docs/experiments/controlled-202612/README.md)

독립 실험은 같은 m-v6에서 매번 다시 시작했고, 세 선별기 모두 세 묶음에서 무작위보다 높은 시험 IoU를 기록했다. 누적 실험은 각 방식의 직전 모델을 이어갔다. GP의 무작위 대비 이득은 **+2.74 → +0.41 → +0.45%p**였고, 최종 IoU는 무작위 68.64%, OLS 68.66%, RF 68.36%, GP 69.09%였다. [발표용 독립·누적 비교와 해석](docs/project-page/independent-study.md) · [누적 가중치](https://github.com/ahnsh03/2026-2-ML/releases/tag/curve-cumulative-20261208)

## 온라인 기본 모델

수동 운전 모니터는 누적 GP 3회차 인지 체크포인트와 그 출력으로 보정한 통합 28열 GP를 사용한다. 품질 추정·검수·클립 녹화가 같은 모델에 연결된다. [실행 방법](docs/guides/온라인_녹화_실행.md) · [가중치와 검증](models/README.md)

## 12월 2일 운영 모델과 개발 이력

**12월2일 갱신: 인지 `m-v6-r4-20261202`, 품질 GP49·검수 GP69, 실행 `gp-downstream-20261202`를 채택했다.** 9영역과 입력 열 순서는 유지하고 새 인지에 맞춰 GP·RF·Cal을 다시 검증했다. [결과와 한계](docs/experiments/환경균형_선별과_동일예산_재학습_20261202.md) · [수치·그림·GT 사례](docs/baselines/downstream_validation_20261202/START_HERE.md) · [실행 안내](docs/guides/온라인_녹화_실행.md)

새 확인 **6날씨×24시간×3구간×5장 = 2,160장**에서 조건을 같은 비중으로 평가했다. 차선 IoU는 r3 **0.73514→0.75233**, 기존 자료만 같은 예산으로 재학습한 대조는 **0.74220**이다. 7개 선별 방식을 비교해 Dev에서 고정한 무작위 선별 자식이 기준을 통과했다. RGB 환경 균형·GP 선별이 전체 IoU에서 무작위보다 우수하다는 근거는 얻지 못했다. GP 선별은 근거리 오류를 더 줄이는 보조 차이가 있었다.

새 GP의 전체 IoU 추정 MAE는 **0.04133**,10% 검수 예산의 가중 오류 회수는 **20.72% 대 무작위10.04%**다. 이 비율은 정밀도나 실제 녹화율이 아니다. 6개 날씨 평균과24개 시간대 평균은 개선됐지만 개별 조건과 모든 오류 유형이 개선된 것은 아니다. 원거리 이진 오류 표적은 전부 양성이라 정상 장면 오경보율은 미정의다. [상충 결과와 한계](docs/baselines/downstream_validation_20261202/CLAIMS.md)를 함께 읽는다.

실제26R1 ROS RGB의 **새 버전 쌍**으로 약2Hz·수신→수락 P95 **0.238초**, 평상시 원본 RGB 저장0·지속 구간 이어쓰기·정상 복귀·9개 anchor 정확 재생을 확인했다. 이번 새 쌍의 기능 시험은 정차한 상태에서 날씨·시각을 바꾼 것으로, 사람 휠 주행과40실기 검증은 별도다. 관찰기는 차량을 제어하지 않으며 GT 탐색 녹화는 기본OFF, 자동 학습 편입은 하지 않는다.

<!-- early-stage-selection-20261202 -->
**12월2일 추가 연구:** 원래 v6의 인공 90:10 희소 환경·128장·세 짝 비교에서 GP 선별이 무작위보다 악천후 IoU +4.777%p, 전체 +3.254%p 개선됐다. 넓은 후보 풀의 GP 우위는 확인하지 못했고 운영 r4는 유지한다. [모든 비교·한계](docs/experiments/초기모델과_선별목표_추가검증_20261202.md) · [발표용 그림·영어 인계](docs/baselines/early_stage_selection_20261202/START_HERE.md).

이전 [r3·576장 확인](docs/baselines/gp_event_20261130/START_HERE.md), [가시성 QA](docs/baselines/visibility_QA_20261130/README.md), [간소 환경군집 미채택](docs/baselines/compact_environment_20261201/START_HERE.md)은 당시 버전의 이력으로 보존한다. 야간0.5나 군집별 IoU 컷을 새 운영 기본으로 강제하지 않았다. BO·GT 정보량 탐색의 추가 성능 이득도 미확정이다.

[12월 2일 영어 페이지 인계](docs/baselines/downstream_validation_20261202/PROJECT_PAGE_HANDOFF.md)에는 당시 검증한 영상·그림이 있다. 영어 8분 발표는 12월 9일, 영어 공개 페이지 제출은 12월 13일이다.

## 저장소 구성

```text
docs/        guides · experiments · archive · baselines · contracts · project-page
sites/       CURVE Paper · CURVE Showcase · 이전 한국어 r4 기록
config/      환경변수 예시·데이터 정책·센서·BEV 설정
docker/      GPU 프로필·ROS 관찰기·수집 및 CPU 실험 이미지
tests/       데이터·모델 신원·학습/평가 누수·경보·선별의 회귀 검증
ros/         데이터 수집·UDP 브리지·메시지 서브모듈
scripts/     컨테이너 실행·동기화·감사·선별·가공
src/         모델 로더·기하 처리·시각화·품질 특징/정답·회귀·선별
third_party/ TwinLiteNet+ 서브모듈
```

## 준비된 환경에서 수동 주행 관찰 시작

팀 레포에서 GPU 서비스와 ROS를 켜고 ROS 셸에 들어간다. RTX 40 PC는 `rtx40` 프로필을 선택한다.

```bash
docker compose --env-file config/local.env -f docker/compose.online.yaml --profile rtx50 --profile ros up -d
docker exec -it data-flywheel-monitor bash
```

ROS 셸에서 관찰기를 실행한다.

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
