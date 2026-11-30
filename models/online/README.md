# 수동 주행용 온라인 관찰기

[current.json](current.json)은 `gp-event-20261130-op2` / `m-v6-r3-20261130` / 품질 GP49 / 검수 GP69를 가리킨다. 가중치·입력 순서·정책 해시를 함께 검증한다. 과거 runtime 포인터는 history에 보존한다.

[온라인 실행 안내](../../docs/guides/온라인_녹화_실행.md)에 따라40/50 GPU 서비스와 ROS 컨테이너를 준비한 뒤 ROS 컨테이너 안에서 실행한다.

```bash
roslaunch ml_quality_monitor online.launch
```

이 런치는 차량을 제어하지 않는다. 실제 수신 RGB는 평상시 RAM 버퍼에만 두고 연속 검수 트리거에서 원본 JPEG clip을 기록한다. HUD는 전체 차선 IoU 추정·GP 불확실성·기록 상태를 표시한다. 온라인 GT와 자동 학습 편입은 없다. `enable_gt_audit:=true`는 정상일 수도 있는 GT 탐색 표본을 별도 기록하는 실험 옵션이다.

## 미채택 연구 버전

`gp-compact-env-20261201-research`는 새960장 확인에서 미채택한RGB4/K5·개별IoU 후보와 같은GP 공통 기준을 재현하기 위한 등록이다. `experimental_never_default`이며 현재 op2 포인터를 바꾸지 않았다. [새 판정과 기능 시험](../../docs/baselines/compact_environment_20261201/START_HERE.md). 연구 모델의69입력/활성65와 현행 검수GP를 혼용하지 않는다.
