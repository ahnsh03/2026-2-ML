# 온라인 검수 실행

`current.json`은 `scripts/online.sh`가 읽는 인지 모델·검수기·녹화 정책의 연결표다. 시작 전에 세 파일의 버전과 해시를 확인한다. 실제 모델은 [카탈로그](../catalog.json)와 각 배포 폴더에 있다. 과거 배포와 기록된 영상의 재생 연결을 보존한다.

`r2-retained-reference-20261129`는 기존에 확인한 r2에 별도 Cal835 자료로 녹화 정책을 연결한 기준 실행이다. 이것을 11/29 새 환경 스윕의 채택 결과로 해석하지 않는다. 기존 정책은 PNG 도메인에서 보정됐고 실제 ROS JPEG 입력에서의 동작·정확도 검증은 별도다. 새 후보는 독립 확인을 통과한 뒤 연결표를 갱신한다. [해당 실험 기록](../../docs/experiments/최종_환경스윕과_온라인녹화_20261129.md)을 함께 확인한다.

```bash
./scripts/online.sh bridge
./scripts/online.sh start --seconds 600
./scripts/online.sh status
./scripts/online.sh stop
./scripts/online.sh export
./scripts/online.sh replay
```

자세한 최초 연결·수동 휠·날씨 스윕·과거 세션 명령은 [온라인 녹화 실행](../../docs/guides/온라인_녹화_실행.md)을 따른다.

`export`는 원본 JPEG를 복사하지 않고 후속 특징 재추출·주석 작업용 RGB 목록과 검증된 MP4를 만든다. RGB 목록은 GT 대기·학습 미승인 상태다. 같은 픽셀의 서로 다른 수신 프레임도 시각 정보를 보존하며, 데이터셋 분할 전에 중복 그룹을 처리해야 한다. 기록된 SDK 상태를 시간 정합이 검증된 GT로 간주하지 않는다.

전방 카메라의 Capture Mode를 끄고 ROS로 연결한 뒤 수동 휠 주행에서도 RGB 관측기로 실행한다. 선택적으로 `./scripts/online.sh conditions --weather 0 1 4 5 --hours 5 7 13 21 --dwell 30`으로 날씨·시간만 바꿀 수 있다. 주행 명령은 발행하지 않는다. 별도 자동 수집 주행기는 연구 도구이며 이 실행기의 기능이 아니다.

녹화 점수는 IoU 임계값이나 확률이 아니다. 연속 2회 점수가 보정 기준을 넘으면 전후 원본 JPEG를 보존하는 검수 요청이다. 온라인 GT는 쓰지 않고, 데이터의 자동 학습 편입도 하지 않는다. 원본 영상은 `ML_SHADOW_ROOT`가 가리키는 로컬 출력 드라이브에 저장한다. 수신·추론 수, 프레임 누락, 모델 해시와 클립의 저장 상태는 각 세션의 영수증으로 확인한다.
