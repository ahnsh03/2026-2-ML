# 검증한 추론 모델과 실행 버전

프로젝트 페이지에서 배포하는 30 m 실험의 차선 인지모델은 **15K-NEW / CUM / GP-R3**이다. 매 회차 새 후보 15,000장에서 GP로 3,000장씩 골라 세 회차에 걸쳐 재학습했다. [가중치 받기](perception/twinlite-medium-gp-r3-30m-20261209/checkpoint.pt) · [체크포인트 해시와 학습 조건](perception/twinlite-medium-gp-r3-30m-20261209/release.json)

12월 8일 통제 실험의 m-v6, 독립 재학습 12건과 중간본, 도로 분할별 OLS·RF·GP는 [실험 가중치 안내](../docs/experiments/controlled-202612/README.md)에서 받는다. 아래 카탈로그는 온라인 서비스와 배포 이력이다.

현재 온라인 기본은 **누적 GP 3회차 인지 + 통합 28열 GP**다. 인지 체크포인트와 GP를 한 쌍으로 검증하고 수동 주행 시 같은 추론값을 HUD와 녹화기에 전달한다. 최근 3회차에서 후보를 골랐던 선별기는 2회차 인지모델 기준이었다. 온라인에 사용한 GP는 3회차 출력으로 다시 적합했다. [실행 버전](online/current.json) · [보정과 검증](review/gp-cumulative-joint28-20261208/adoption.json) · [ROS 녹화 검증](review/gp-cumulative-joint28-20261208/ros_replay.json) · [실행 방법](../docs/guides/온라인_녹화_실행.md)

## 12월 2일 r4 운영 이력

새2,160장(6날씨×24시간×3짧은 구간×5장)의 조건 균등 차선 IoU는 r3 **0.73514→0.75233**이다.7개 방식에서 Dev로 고정한 무작위 선별 자식이며, GP/환경 균형 선별이 전체 IoU에서 무작위보다 좋다는 결과는 아니다. GP의 근거리 오류 개선과 평균 IoU는 상충 결과로 기록했다.

[r4 release](perception/m-v6-r4-20261202/release.json)는 같은 r3에서 새2,560장+누적34,193장을 사용한 원 실행30k 중 **공통10k snapshot**의 정확한 추론 가중치다. 선택 시점의 실제 방문36,753장·new40k/replay40k 투입·원 실행/선택 시점 시간·부모r3·해시를 구분한다. 인지 가중치는 약2MB이며 optimizer와 전체 학습 원장은 포함하지 않는다. 원래 v6 train26,001장과 이전 실험 예산4,096장을 혼용하지 않는다.

새 NN의 출력으로 GP/RF/Cal을 다시 만들었다. 품질 GP MAE **0.04133**,10% 검수 예산의 가중 오류 회수 **20.72% 대 무작위10.04%**다. RF 비교는 품질49/검수49열이고 GP는49/69열이므로 오류 head의 알고리즘만 비교한 것은 아니다. `GP_only`는 채택 GP의 별칭, `RF_only`는 고정 진단 대조다. 원천 환경408과 전체 추출 합집합471열을 GP 입력69열과 구분한다.

```bash
git submodule update --init
PYTHONPATH=src python3 -m quality_estimation.active_perception
```

수동 운전 관찰기는 [컨테이너/카메라 준비](../docs/guides/온라인_녹화_실행.md) 뒤 다음 한 줄로 실행한다.

```bash
roslaunch ml_quality_monitor online.launch
```

코드/모델을 pull했다면 관찰기 종료 후 `docker restart data-flywheel-inference`로 GPU 서비스를 다시 읽힌다. 브리지까지 재시작하지 않았다면 카메라 ROS 연결은 유지된다. 새 모델과 오래 실행 중인 다른 버전 GP를 섞으면 런치가 거절한다.

당시 r4 쌍은 실제5070Ti/26R1 ROS의 정차·날씨 전환에서1.997Hz, 수신→수락 P95 0.2384초, 평상시 원본 저장0·정상 복귀·9anchor 재생 오차0을 확인했다. [native 영수증](review/gp-downstream-20261202/native_acceptance.json)을 따른다. 기록 진입/이탈은 **0.767046/0.690342**이며 IoU가 아닌 GP 효용 단위다. 실제 사람이 휠을 조작한 시험과40실기는 별도다.

번들 `policy.json`의 `adopted:false`/`frozen_confirmation_candidate`는 동결 당시 설정이다. 채택 사실은 별도 `adoption.json`·`native_acceptance.json`·catalog·current로 판단한다. 표시를 위해 검증한 모델/정책 바이트를 덮어쓰지 않는다.

원거리 오류 표적이 새 확인에서 전부 양성이라 공동 정상 오경보율은 미정의다. GP90% 구간 포함률97.41%는 평균 폭0.3890과 함께 해석한다. 자동 학습 편입·온라인 GT는 꺼져 있고, 선택적 불확실성 탐색은 실패 판정이 아니다.

## 이전 실행과 연구 버전

r2/r3 가중치·번들·포인터를 보존했고 r3/op2는 [history](online/history/gp-event-20261130-op2.json)에서 확인한다. [11/30의576장 결과](../docs/baselines/gp_event_20261130/START_HERE.md)·r3 주행 영상은 당시 버전 근거다. 실제 모델/코드/정책/수치 환경을 맞춘 뒤 역사적 세션을 재생한다.

`gp-compact-env-20261201-research`의RGB4/K5·개별IoU는 미채택 연구 버전이다. [기존 새960장 결과](../docs/baselines/compact_environment_20261201/START_HERE.md)와 이번 재학습의 전체 IoU 우위 미확인 결과를 보존했다. 40/50프로필은 [개발환경](../docs/guides/개발환경.md)을 따른다.
