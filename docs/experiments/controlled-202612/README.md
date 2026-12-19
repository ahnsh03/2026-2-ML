# 20480-MV6 · CURVE 실험과 가중치

이 원장의 `baseline`과 `GPr3`는 20,480장 m-v6 실험의 표기다. 15,000장·30m 실험의 B0와 GP3는 별도 가중치다. [두 실험의 ID와 평가 지표](../study-index/README.md)

[발표용 분석](../../project-page/independent-study.md)에서 두 설계를 나란히 볼 수 있다. 독립 실험은 회차마다 같은 원본 m-v6에서 시작하고, 누적 실험은 방식별 직전 모델을 이어간다. 아래 원장에는 같은 회차의 검수량, 평가 분모와 가중치가 기록돼 있다.

## 발표·웹사이트의 인지모델 표기

`baseline`은 원본 m-v6의 EMA 체크포인트다. 누적 실험의 차선 인지모델은 **데이터 선별 방식 + 누적 회차**로 표시한다. 각 단계의 최종 가중치는 18,000스텝 체크포인트다.

| 선별 방식 | 신규 4,096장 | 누적 8,192장 | 누적 12,288장 |
|---|---|---|---|
| 무작위(RD) | RDr1 | RDr2 | RDr3 |
| 선형회귀(OLS) | OLSr1 | OLSr2 | OLSr3 |
| 랜덤 포레스트(RF) | RFr1 | RFr2 | RFr3 |
| 가우시안 프로세스(GP) | GPr1 | GPr2 | GPr3 |

독립 실험은 ‘독립 GP 2회차’처럼 표시한다. 독립 1회차만 누적 1단계와 가중치를 공유한다. 이전 개발 실험의 모델을 인용할 때는 `m-v6-r3-20261130`처럼 날짜가 있는 당시 모델 ID를 쓴다. [누적 가중치·부모 해시](cumulative-weights.csv) · [GPr3 배포 정보](../../../models/perception/m-v6-cumulative-gp3-20261208/release.json)

## 실험 자료

| 확인할 자료 | 위치 |
|---|---|
| 교정 GT 독립 12건, 선별·시험 점수와 해시 | [공식 결과 원장](../../../scripts/experiments/three_round_corrected_20261207/results/), [품질 추정 결과](../../../sites/lanes-in-focus/dist/results/quality-diagnostics.csv) |
| 누적 12개 평가 지점, 검수 당시 부모별 오류와 기존셋 유지 성능 | [누적 시험·유지 성능](../../../scripts/experiments/cumulative_corrected_20261208/results/cumulative.csv) · [부모별 선별 결과](../../../scripts/experiments/cumulative_corrected_20261208/results/cumulative_selection.csv) · [체크포인트 계보](cumulative-weights.csv) |
| m-v6 원본, 12개 최종본, 12개 10k 중간본 | [인지 가중치 ZIP](https://github.com/ahnsh03/2026-2-CURVE/releases/download/curve-independent-20261208/independent-perception.zip), [모델별 SHA-256와 ZIP 안의 경로](independent-weights.csv) |
| 도로 5분할 × OLS·RF·GP, 학습 및 보정 ID, 순위 보정값 | [선별기 ZIP](https://github.com/ahnsh03/2026-2-CURVE/releases/download/curve-independent-20261208/independent-selectors.zip) |
| 61,417프레임의 예측·사후 정답·선택 ID, 특징, 체크포인트별 시험값 | [독립 실험 수치 ZIP](https://github.com/ahnsh03/2026-2-CURVE/releases/download/curve-independent-20261208/independent-evidence.zip) |
| 고정 입력 목록과 실험 당시 공개 가능한 소스 사본 | [프로토콜 ZIP](https://github.com/ahnsh03/2026-2-CURVE/releases/download/curve-independent-20261208/independent-protocol.zip), [고정 조건](../../../scripts/experiments/three_round_corrected_20261207/locked/experiment.json) |
| 후보 IoU 추정·선별·학습·평가 소스 | [독립 실행](../../../scripts/experiments/three_round_corrected_20261207/), [누적 실행](../../../scripts/experiments/cumulative_corrected_20261208/), [특징 수 개발 비교](../../../scripts/experiments/curve_feature_width_20261207/) |
| 온라인 시연에 쓰는 모델 | [모델 카탈로그](../../../models/catalog.json), [온라인 모니터 버전과 용도](../../project-page/monitor.md) |

인지·선별기·프레임 수치·프로토콜 ZIP과 추가 학습 원장은 같은 저장소의 [GitHub Release](https://github.com/ahnsh03/2026-2-CURVE/releases/tag/curve-independent-20261208)에 있다. 발표에 필요한 집계는 일반 `git clone`으로도 볼 수 있다. 릴리스에는 원본 주행 영상 대신 해시로 식별한 표본과 파생 수치를 담았다. m-v6 원본 체크포인트와 각 10k·18k 인지 모델은 같은 ZIP에 있다. ZIP마다 내부 파일의 SHA-256을 실었다. 원본 절대 경로가 적힌 실행 기록은 당시의 마운트 구성을 나타낸다. 학습용 마운트와 로컬 환경 변수는 연구자의 환경에서 설정한다.

### GPU 없이 발표 수치 확인하기

저장소 루트에서 실행한다. 품질 재집계에는 NumPy와 SciPy가 필요하다. 공개 선별기 재생은 Python 3.12.13, scikit-learn 1.9.1, joblib 1.6.0에서 검증했다.

```bash
mkdir -p curve-artifacts
gh release download curve-independent-20261208 --repo ahnsh03/2026-2-CURVE --dir curve-artifacts
(cd curve-artifacts && sha256sum -c independent-SHA256SUMS.txt && sha256sum -c independent-training-SHA256SUMS.txt)
python3 scripts/experiments/curve_release/analyze_quality.py \
  --evidence curve-artifacts/independent-evidence.zip \
  --selectors curve-artifacts/independent-selectors.zip \
  --protocol curve-artifacts/independent-protocol.zip \
  --selection-csv sites/curve/dist/results/independent/selection.csv \
  --out curve-artifacts/quality
diff -u sites/curve/dist/results/independent/quality-diagnostics.csv curve-artifacts/quality/quality-diagnostics.csv
```

각 ZIP을 별도 디렉터리에 풀면 그 안에서도 `sha256sum -c SHA256SUMS`로 내부 파일을 확인할 수 있다. 선별 목록 확정 시점의 점수와 나중에 연결한 정답은 별도 NPZ로 보존했다. 특징 수 개발 비교에는 교정 이전 라벨을 사용했다. 최종 성능 표에는 교정 GT로 재평가한 독립 실험을 사용한다.


### 검수와 재학습 표를 원자료에서 확인하기

아래 명령은 실험 요약표를 다시 인용하는 대신, 실제 선택 ID를 사후 중요 오류 표적과 조인한다. 별도 시험의 각 도로·날씨·시간 조합 안에서 5장분의 TP·FP·FN 픽셀을 합친 뒤 432개 IoU를 동일 가중해 독립 12개 원장 값과 대조한다. NumPy만 필요하다.

```bash
python3 scripts/experiments/curve_release/verify_outcomes.py curve-artifacts
```

### 인지 가중치 한 개로 차선 마스크 만들기

저장소가 쓰는 PyTorch·OpenCV 환경에서 아래 예시는 독립 2회차 GP가 선별한 데이터로 재학습한 **차선 인지모델**을 CPU로 실행한다. 출력 PNG는 원본 이미지와 같은 크기의 클래스 ID 맵이다(0 배경, 1 흰색 차선, 2 황색 차선, 3 정지선). 기본 m-v6의 `baseline/best_mean.pt`는 `--weights ema`를 사용한다. 저장소에 있는 RGB 한 장에 대해 공개 원본과 12개 독립 최종본, 12개 중간본 모두 실제 CPU 추론을 확인했다.

```bash
git submodule update --init third_party/TwinLiteNetPlus
unzip -q curve-artifacts/independent-perception.zip -d curve-artifacts/perception
digest=$(awk -F, '$1=="round2" && $2=="GP" && $3==18000 {print $5}' docs/experiments/controlled-202612/independent-weights.csv)
PYTHONPATH=src TWINLITE_ROOT="$PWD/third_party/TwinLiteNetPlus" python3 scripts/experiments/curve_release/preview_checkpoint.py \
  curve-artifacts/perception/round2/GP/checkpoint.pt "$digest" \
  sites/curve/dist/assets/storm-approach/RGB.png curve-artifacts/lane-classes.png
```

### 공개 가중치로 직접 점수 재현하기

아래 명령은 위에서 받은 릴리스 ZIP의 SHA-256을 먼저 확인한 뒤, 2회차 각 도로 분할에서 12장씩 읽는다. 학습된 OLS·RF·GP 15개를 실제로 불러와 외형 그룹, 예상 IoU, 세 공간 오류 예측과 검수 순위 점수를 원래 동결한 값과 비교한다. NumPy, SciPy, scikit-learn과 joblib을 사용하며 GPU와 MORAI는 필요하지 않다. `--collection round2` 또는 `--collection round3`와 `--per-fold`로 대조 범위를 지정한다. 릴리스에서 다시 받은 15개 모델로 새 두 세션 40,937장의 환경 그룹과 세 모델 예측(122,811건)을 원장과 대조했다. [근거가 된 환경 군집의 분할별 중심·스케일·경계](../../../scripts/experiments/three_round_corrected_20261207/locked/appearance-model.json)

```bash
PYTHONPATH=src python3 scripts/experiments/curve_release/replay_selectors.py curve-artifacts
```

### 28열을 고른 개발 근거

[특징 수 개발 아카이브](https://github.com/ahnsh03/2026-2-CURVE/releases/tag/curve-feature-development-20261205)는 교정 이전 개발 데이터의 실험을 보존한다. 5개 분할에서 저장한 28열·49열·57열 통합 GP와 품질 28열/오류 49열 분리 GP의 실제 가중치 25개가 있다. 5개 분할에서 품질·오류 헤드를 각각 저장한 분리형은 10개 파일이다. 같은 원본의 분할·입력 특징·환경 군집·사후 표적·추정값도 함께 받을 수 있다. 추가 비교한 통합 69열과 분리 49/69열은 당시 프로그램이 비교 수치를 저장했다. 구성별 학습 및 계산 방법은 [특징 수 비교 소스](../../../scripts/experiments/curve_feature_width_20261207/)에 있다. [가중치별 원 해시](feature-weight-index.csv) · [릴리스 전체 SHA-256](feature-SHA256SUMS.txt)


### 누적 모델을 이어갈 때의 품질 추정

[누적 실험 릴리스](https://github.com/ahnsh03/2026-2-CURVE/releases/tag/curve-cumulative-20261208)에는 부모별 10k·18k 인지 가중치, 재보정 선별기, 부모 계보와 평가를 방식·단계별로 묶었다. 1단계 가중치는 독립 릴리스의 같은 파일을 사용한다.

후보 GT는 **네 방식의 선택 목록을 모두 동결한 뒤** 열었다. 예측 점수, 정답, 부모 신원, 선택 목록 해시를 대조한 [부모별 IoU 추정·회수 결과](../../../sites/curve/dist/results/independent/cumulative-parent-quality.csv)에서 각 방식은 자기 직전 차선 모델을 기준으로 평가한다. 이 표는 선별 시점의 검수 결과다. 동일 최종 시험의 재학습 성능은 별도의 단계 표에 둔다.

```bash
python3 scripts/experiments/curve_release/analyze_trajectories.py \
  curve-artifacts/cumulative-evidence.zip curve-artifacts/cumulative-parent-quality.csv
diff -u sites/curve/dist/results/independent/cumulative-parent-quality.csv curve-artifacts/cumulative-parent-quality.csv
```

### 실제 학습에 들어간 표본과 단계별 로그

[독립 학습 원장 ZIP](https://github.com/ahnsh03/2026-2-CURVE/releases/download/curve-independent-20261208/independent-training-records.zip)에는 완료한 12개 실행의 해시와 대조한 신규·재학습 입력 목록, 학습 멤버십, 스텝 로그, 소스, 프로토콜 및 실행 기록이 있다. ZIP의 `training-files.csv`에는 원래 실행 경로, ZIP 안의 위치와 SHA-256이 들어 있다. 같은 원래 데이터 재생 목록처럼 바이트가 동일한 파일은 한 번만 저장했다. 인지 가중치는 앞의 별도 인지 모델 ZIP에서 받는다. [학습 원장 ZIP 체크섬](independent-training-SHA256SUMS.txt)

수집 영상의 차선 GT를 교정한 원래 감사에서 1회차 1,988장의 교차로 점선 분류를 수정했다. 2회차는 입력 오류 12장, 3회차는 11장을 제외해 최종 후보가 20,468장과 20,469장이다. 원본 영상·마스크의 추적 정보는 공개한 고정 표본 목록과 평가 패널의 해시에 있다. [해시를 대조한 GT 전수검사 요약 사본](gt-audit.json)


### 3단계 가중치와 공통 시험 재현

각 누적 단계의 원본·아카이브 경로와 SHA-256을 [누적 가중치 색인](cumulative-weights.csv)에서 대조할 수 있다. 총 12개 최종 평가 지점 가운데 4개는 독립 1회차를 공유한다. 추가 학습 8건의 10k·18k 인지 가중치 16개와 새로 맞춘 선별기 30개(두 단계 × 세 학습 방식 × 다섯 분할)를 배포했다. 누적 학습 원장 ZIP에는 단계 2·3의 시드·부모·신규 및 이전 학습 멤버십·스텝 로그·실행 소스가 들어 있다. [원래 검사기로 검증한 누적 계보](../../../scripts/experiments/cumulative_corrected_20261208/results/final_audit.json) · [누적 릴리스 전체 SHA-256](cumulative-SHA256SUMS.txt)

```bash
gh release download curve-cumulative-20261208 --repo ahnsh03/2026-2-CURVE --dir curve-artifacts --skip-existing
(cd curve-artifacts && sha256sum -c cumulative-SHA256SUMS.txt)
python3 scripts/experiments/curve_release/verify_outcomes.py curve-artifacts --cumulative
```


실험 작업공간의 최종 [집계 명세와 해시](../../../scripts/experiments/cumulative_corrected_20261208/results/release.json)에는 한국어 요약, 독립·누적 표와 그래프, 가중치 및 검수 원장 등 9개 파일이 있다. [실행 시 자동 생성한 발표용 표와 요약](../../../scripts/experiments/cumulative_corrected_20261208/results/발표요약.md)

### 부모 모델별 검수 순위 재현

독립·누적 릴리스를 같은 디렉터리에 받으면 다음 두 명령으로 누적 단계 2·3의 OLS·RF·GP 선별기를 복원할 수 있다. 각 단계에서 방식별 부모 체크포인트 신원을 확인하고 후보 전체의 외형 그룹, 예상 IoU, 세 공간 오류 점수, 환경별 검수 기준과 순위를 재계산한다.

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/experiments/curve_release/replay_selectors.py curve-artifacts --cumulative --collection round2
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/experiments/curve_release/replay_selectors.py curve-artifacts --cumulative --collection round3
```

공개 가중치 30개로 후보 예측 122,811건을 재생했다. 예상 IoU와 세 공간 오류 점수는 원장과 절대 오차 `1e-8` 이내로 일치했다. 2단계 RF의 후보 한 장에서는 부동소수점 반올림으로 보정 표의 동점 경계를 넘어 우선순위 백분위가 0.42832에서 0.42742로 바뀌었다. 두 단계에서 세 방식이 선택한 24,576개 항목(각 4,096개)은 표본 ID와 순서까지 동결한 목록과 일치했다. GitHub에서 다시 받은 독립·누적 인지 체크포인트 41개도 같은 공개 프레임으로 CPU 추론을 확인했다.
