# 누적 3회차 모델의 온라인 GP 보정

실험 당시 3회차 선별기는 2회차 인지모델의 오류를 추정한다. 3회차 최종 인지모델을 서비스하려면 그 가중치로 특징과 정답을 새로 계산해야 한다. 이 보정 작업은 완료한 독립·누적 실험 원장과 분리한다.

- `refit.py`는 GP 방식으로 이전에 편입한 12,288장에서 도로 분할 2–4의 유효 표본 1,400장으로 적합하고 분할 1의 1,000장으로 구간과 녹화 점수를 보정한다. 교정 GT, 9영역, 28열, 기존 분할 0의 커널 설정·외관 중심을 사용한다. 시험 2,160장은 쓰지 않는다.
- 실행 컨테이너에서 `/study`는 독립 실험의 코드·고정 목록, `/cumulative`는 누적 실험 코드, `/storage`와 `/bank`는 각각의 원본 실행 원장이다. `/pilot`은 시험 회차 revalidation, `/archive`는 MORAI 원본 데이터셋, `/checkpoints`는 원본 가중치, `/out`은 작업 폴더다. 독립·누적 실행과 동일한 경로를 사용한다. `PYTHONPATH`에 `/cumulative:/study:/repo/src:/repo/ros/src/data_collection/src:/pilot`을 포함해 `python refit.py`를 실행한다.
- 저장소 루트에서 `PYTHONPATH=src python scripts/experiments/online_cumulative_20261208/package.py <refit 출력 폴더> <누적 3회차 GP model 폴더>`로 가중치와 정책을 연결한다. 이 명령은 저장소의 현재 모델 포인터를 갱신한다.
- [적합·검증 원장](../../../models/review/gp-cumulative-joint28-20261208/adoption.json)에는 도로 분리 결과와 입력 해시가 있다. [ROS 재생 원장](../../../models/review/gp-cumulative-joint28-20261208/ros_replay.json)에는 정상·검수 예시 두 장의 실서비스 응답, JPEG 저장과 재현 오차가 있다. 두 예시는 녹화 상태 전환 확인을 위해 선택했다.

오프라인에서는 임계 아래 후보부터 검수 점수 순으로 뽑고 부족하면 임계와의 차이가 작은 프레임 순으로 예산을 채운다. 온라인은 미래 프레임을 기다리지 않고 현재 점수와 연속 횟수로 기록한다. 540장 진단에서 검수 진입 점수에 도달한 프레임은 26장, 이 중 중요 오류는 6장이었고 전체 중요 오류는 20장이었다. 이 수치는 고정 예산에서 산출한 회차별 회수율과 모집단·분모가 다르다.
