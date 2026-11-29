# 수동 주행용 GP 관찰기와 이벤트 기록

주 실행은 **컨테이너 안의 `roslaunch ml_quality_monitor online.launch`**다. [현재 포인터](../../../models/online/current.json)가 인지·GP·기록/탐색 정책을 함께 고정하며, 다른 버전의 가중치나 정책을 섞으면 시작을 거부한다. 이 런치는 GP 품질/검수 쌍을 요구한다. 현재 게시·확인 범위는 [GP 단위 결과](../../experiments/GP_기본검수와_이벤트로깅_20261130.md)와 [배포 모델](../../../models/README.md)을 먼저 확인한다.

## 처음 한 번 준비

출력 드라이브는 Git 밖 `config/local.env`의 `ML_SHADOW_ROOT`로 지정한다. 예시 경로를 실제 출력 볼륨으로 바꾼다. 기본 기록 제한은 최소20GiB 여유·최대2GiB 원본 클립이다.

```bash
ML_SHADOW_ROOT="/path/to/outputs/online"
```

팀 저장소 루트에서 실행한다.40계열은 첫 명령의 `rtx50`과 compose 프로필을 `rtx40`으로 바꾼다. 두 GPU 프로필을 동시에 켜지 않는다. 실제40 GPU 확인은 해당 장비를 가진 팀원이 수행한다.

```bash
git submodule update --init
./scripts/build_perception_image.sh rtx50
docker compose --env-file config/local.env -f docker/compose.online.yaml \
  --profile rtx50 --profile ros build ros
docker compose --env-file config/local.env -f docker/compose.online.yaml \
  --profile rtx50 --profile ros up -d
```

GPU 서비스와 ROS bridge를 띄우는 단계다. 관찰기 노드는 아직 시작하지 않는다. 새 ROS 이미지는 공개 `ros:noetic` 기반으로 직접 빌드하며 별도의 과거 shadow 이미지를 요구하지 않는다. [개발 환경](../../guides/개발환경.md) · [compose](../../../docker/compose.online.yaml)

## 26R1 전방 카메라 연결

전방 Camera-1의 기존 고정 배치·1280×720·FOV90°·JPEG quality90을 유지한다.9영역은 이 카메라 배치를 전제로 하며 다른 센서 배치에 그대로 적용하는 설정이 아니다.

1. `View > Sensor List` 또는 F5에서 **Camera-1의 Capture Mode를 끈다.** F5 자체는 목록을 여는 키다. 센서 행의 preview 버튼과 Capture Mode 버튼을 구분한다. [MORAI Sensor List 안내](https://help-morai-sim-en.scrollhelp.site/morai-sim-standard-en/sensor-list)
2. F3의 센서 설정에서 Camera-1을 ROS `127.0.0.1:9090`, topic `/image_jpeg/compressed`, frame ID `Camera-1`로 연결한다.
3. SDK 동기4채널 수집을 마쳤거나 bridge/시뮬레이터를 다시 시작했다면 Capture Mode OFF와 **Connect**를 다시 확인한다. 일반적인 관찰기 종료·재실행은 같은 bridge를 유지한다.

자동 수집을 막 끝냈다면 연구용 주행기와 UDP relay를 먼저 종료한다. relay의 마지막 Park 패킷이 끝난 뒤 사용자 운전 모드로 전환한다. 관찰기 자체는 차량 모드를 바꾸지 않는다.

## 매번 실행

```bash
docker exec -it ml-quality-ros bash
```

컨테이너 안에서 다음 한 줄을 실행한다.

```bash
roslaunch ml_quality_monitor online.launch
```

브라우저에서 **http://localhost:8765**를 연다. 사용자는 MORAI에서 휠·브레이크로 운전한다. 관찰기는 전방 RGB를 구독하고 `/ml_quality/status`, `/ml_quality/debug/compressed`와 진단 화면만 제공한다. 차량 제어·날씨 변경·SDK·GT 입력은 이 런치에 들어가지 않는다.

- 화면 전체 IoU 추정과 보정된90% 예측 구간, 검수 점수와 진입 경계를 표시한다. 실제 IoU를 온라인 측정한 값이 아니다.
- 기본 화면은 최신 RGB를 최대10Hz로 갱신하고, 마지막 추론 마스크를 작은 별도 창에 표시한다. GP 목표 주기는2Hz다. 오래된 마스크를 새 RGB 위에 덧그리지 않는다.
- `Scored RGB age`는 마지막 추론에 사용한 영상의 수신 이후 경과 시간이다. `RX->GP P95`는 받아들인 결과의 수신→반영 지연이며 카메라 노출 이후 전체 지연을 뜻하지 않는다.
- `MONITORING / RGB IN RAM`에서는 원본 RGB를 디스크에 쓰지 않는다. `RECORDING: REVIEW EPISODE`에서만 검수 구간을 기록하고, 정상 복귀 뒤에는 후행 문맥을 저장한다. 저장 용량이 막히면 `RECORDING BLOCKED`를 표시한다.

같은 추론 프레임 위의 예측 overlay를 자세히 보고 싶다면 종료 후 다음처럼 실행한다. 이 보기의 영상 갱신 속도는 추론 주기와 같다.

```bash
roslaunch ml_quality_monitor online.launch debug_image_mode:=paired_prediction
```

종료는 **이 roslaunch 터미널에서 Ctrl-C**다. 마지막 클립·트리거·anchor를 닫고 종료한다. GPU 서비스와 bridge는 남아 다음 실행에 재사용한다. 새 세션은 이전 관찰기 종료 후 시작한다.

`git pull`로 코드/모델을 갱신했다면 관찰기를 종료한 상태에서 호스트의 `docker restart ml-quality-gpu`로 GPU 서비스를 다시 읽힌 뒤 런치한다. bridge는 유지하므로 이 재시작만으로 카메라 ROS를 다시 연결할 필요는 없다. 런치는 모델 해시뿐 아니라 서비스가 읽은 추론 소스와 현재 checkout도 대조해 오래 실행 중인 코드와 새 파일의 혼용을 거부한다.

## 불확실성의 GT 탐색은 선택 기능

기본 실행의 `GT EXPLORATION`은 OFF다. 불확실성이 높다는 이유로 정상일 수도 있는 장면을 실패라고 표시하지 않는다. 별도 GT 확보 실험을 할 때만 다음처럼 켠다.

```bash
roslaunch ml_quality_monitor online.launch enable_gt_audit:=true
```

이 모드는 오류 검수와 별도로, 품질 GP의 조건부 정보량이 높은 표본을 작은 quota로 기록한다. `RECORDING: GT AUDIT`는 실패 판정이 아니다. 최대600초당4회·60초 간격·계획 anchor16개를 사용한다. 온라인 GT 관측이나 GP 평균/가중치 갱신은 하지 않는다. [정보량의 근거와 한계](../../baselines/참고논문_베이스라인.md#10-gp-불확실성을-gt-탐색에-쓰는-근거-20261130)

## 저장 구조와 재가공

호스트의 `$ML_SHADOW_ROOT/events/<session>/`가 컨테이너의 `/sessions/events/<session>/`다. `/sessions/events/active.json`에서 마지막 세션 이름을 확인한다.

- `archive/events/episode_*/`: 실제 트리거 구간의 원본 JPEG, 수신 시각·ROS header·ID·해시와 clip 영수증.
- `review/predictions.jsonl`: 기록된 trigger anchor의 특징·GP 예측·계획 GT 탐색 값과 모델 식별자.
- `review/triggers.jsonl`, `review/acquisition_commits.jsonl`: 기록 요청과 미래 GT 후보의 중복 할인 계획. GT를 이미 얻었다는 기록이 아니다.
- `status.json`, `observer_configuration.json`: 최종 카운터·지연·저장 중단 이유와 화면/처리 설정. 평상시 예측 이력은 누적 저장하지 않는다.

RAM 문맥은 전5초, 기록 후 문맥은10초다. 오류가 지속되면 최대30초 구간을 이어 쓰며, 겹친 prebuffer로 경계를 보존한다. 이전 실행기의30초 cooldown으로 생기던 기록 공백을 사용하지 않는다. 시작·종료·quota 경계의 실제 길이는 각 영수증을 따른다.

종료 후 컨테이너에서 원본을 복사하지 않는 RGB 목록을 만들 수 있다. 출력 이름은 새 이름을 사용한다.

```bash
event_session=/sessions/events/SESSION_ID
python3 /workspace/scripts/experiments/gp_event_20261130/export_event_manifest.py \
  --session "$event_session" --data-root /sessions \
  --output /sessions/corpora/NEW_EXPORT_ID
```

내보내기는 모든 이미지 파일이 실제 모델에 연결된 트리거/클립 목록 안에 있는지 별도로 검사하고, 겹친 클립의 같은 수신 ID를 한 번만 참조한다. 원본 JPEG 재압축은 거부한다. 결과는 **GT 대기·학습 미승인** 자료다. header만으로 정확한 simulator GT를 복원할 수 없으므로 별도 정답 연결·QA가 필요하다.

정확 재생은 [event anchor 재생기](../../../scripts/experiments/gp_event_20261130/replay_event_anchors.py)로 **기록된 인지/GP·소스·같은 수치 환경**을 사용한다. 평상시 RGB는 없으므로 전 프레임 재현이 아니다.40에서 새로 기록한 세션은40에서 재생하고,50→40 차이는 별도 진단으로 남긴다. 과거 버전은 [카탈로그](../../../models/catalog.json)의 이력에 보존한다.

## 선택적인 환경 변경과 시연

별도의 호스트 터미널에서 실행하면 날씨·시간만 바꾸고 끝날 때 복구한다. 생성된 제공 SDK 패키지가 로컬 `external/morai_grpc_proto` 또는 `ML_SIM_PROTO_ROOT`에 있어야 한다. SDK가 없어도 ROS 관찰기는 실행할 수 있다.

```bash
./scripts/online.sh conditions --weather 0 1 2 3 4 5 --hours 5 6 13 21 --dwell 30
./scripts/online.sh conditions-stop
```

날씨는0Sunny/1Cloudy/2Foggy/3Storm/4Rainy/5Snowy다. 수동 휠 주행과 함께 쓸 수 있다. 별도 `smooth_demo_drive.py`는 차량을 움직이는 연구용 제어기이며, 수동 휠 주행과 동시에 사용하지 않는다.

발표용 HUD 영상은 별도 `record_debug_video.py`로 의도적으로 녹화한다. 이 시연 영상에는 평상시 화면도 들어가며, 이벤트 데이터셋의 idle RGB 기록을 켜는 기능은 아니다. [실험·재생·그림 도구](../../../scripts/experiments/gp_event_20261130/README.md)를 따른다.

이전 `online.sh start/export/replay`와 [shadow 실행](../../guides/shadow_실행.md)은 과거 archive 세션용이다. 새 GP event-only 포인터에서 옛 `start`는 일반 RGB archive를 잘못 켜지 않도록 거부한다. 수동 관찰기의 시작/종료는 위 ROS launch를 기준으로 한다.
