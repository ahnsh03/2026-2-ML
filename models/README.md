# 검증한 배포 모델

현재 실행은 **gp-event-20261130-op2**, 인지 **m-v6-r3-20261130**, 품질 **GP49**, 검수 **GP69**다.9영역 정의를 사용한다. [실행 manifest](online/current.json)와 [catalog](catalog.json)가 신원·번들·정책의 정본이다. [새 확인 결과](../docs/baselines/gp_event_20261130/README.md)

인지 가중치·추론 전용 GP/RF 비교 번들을 Git에 포함해 팀원이 pull 후 사용할 수 있다. 원본·optimizer·전체 학습 원장은 외부 볼륨에 둔다. 새 인지는 약2MB이며 기존 r2는 과거 버전으로 보존했다. 선택한3,072장과 누적31,121장을 모두 실제로 방문한18,000step 자식이며, 같은 부모에서 시작한 무작위/GP/GT환경 군 중 Dev 순서로 정했다. GP 선별이 재학습에서 더 좋았다는 뜻은 아니다.

```bash
git submodule update --init
PYTHONPATH=src python3 -m quality_estimation.active_perception
```

수동 주행 관찰기는 [컨테이너 준비와 ROS 런치](../docs/guides/온라인_녹화_실행.md)를 따른다. 이전 `scripts/online.sh start`는 새 GP 런타임에서 거절한다. 기본 ROS 런치는 차량 명령·GT 입력 없이 검수 구간만 기록한다.

Q49/검수69의 입력 순서는 번들 manifest를 따른다. GP_only는 채택 GP의 별칭이고 RF_only는 고정 비교용이다. 새 확인 결과로 사후 primary를 바꾸지 않았다. 환경 모듈은408원천 특징을 사용하며 전체 원천 합집합471열과 회귀 입력69열을 구분한다.

번들 안 `policy.json`의 `adopted:false`/`frozen_confirmation_candidate`는 동결 당시 설정을 보존한 값이다. 현재 채택 결과는 별도 `adoption.json`, catalog와 current 포인터로 판단한다. 이 값을 사후 바꾸면 검증한 정책/번들 해시가 달라지므로 채택 표시를 위해 가중치나 동결 정책을 덮어쓰지 않는다.

40/50프로필은 [개발환경](../docs/guides/개발환경.md), 갱신 기준은 [재학습 가이드](../docs/guides/인지모델_재학습과_갱신판정.md)를 따른다. 실제40계열 재현과 사람의 휠 조작 시험은 별도다.

11월30일의 [가시성·환경 조건부 후속 실험](../docs/baselines/visibility_policy_20261130/START_HERE.md)은 새 성분 GP와 환경별 기준을 배포하지 않았다. 최종 확인에서 추가 이득0·근거리 FP3장으로 사전 기준을 통과하지 못했다. 인지 가중치·Q49/검수69·current/catalog 해시는 유지했다. 연구용75열 FN 모델·성분당26열 GP·새 photometric_pca8 군집을 현행 온라인 모델로 읽지 않는다.

## 미채택 연구 버전

`gp-compact-env-20261201-research`는 새960장 확인에서 미채택한RGB4/K5·개별IoU 후보와 같은GP 공통 기준을 재현하기 위한 등록이다. `experimental_never_default`이며 현재 op2 포인터를 바꾸지 않았다. [새 판정과 기능 시험](../docs/baselines/compact_environment_20261201/START_HERE.md). 연구 모델의69입력/활성65와 현행 검수GP를 혼용하지 않는다.
