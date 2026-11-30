# 가시성 검수 도구와 시간 재생 진단

[앞선 환경별 기준의 미채택 결과](../visibility_policy_20261130/START_HERE.md)를 보완하는 **열린 개발 자료 진단**이다. 최종480장 확인, 정답 정의, 모델·온라인 임계를 바꾸지 않았다. 이번에도 실제 가시성 정답을 확보했다고 주장하지 않는다.

현재 운영은 인지 r3·품질 GP49·검수 GP69·9영역·op2다. 전체 IoU0.7을 직접 실패 경계로 사용하지 않는다. **환경은 검수의 맥락이며, 야간·교차로라는 이유로 보이는 차선의 누락이나 잘못된 클래스 예측을 면제하지 않는다.**

## 시간 재생에서 확인한 것

첫 번째 미채택 확인 자료를 명시적으로 열린 Dev로 전환한 뒤96개 조건·1,675프레임을 재생했다. 추론 입력에서는 GT와 시뮬 날씨·시각을 제거했다. 고정한 GP 예측을 먼저 재생하고 그 뒤 대리 정답을 연결했다. 단순 진입 점수뿐 아니라 실제 `EventOnlyMonitor`의 연속 진입·이탈, tick, 전5초·후10초 버퍼와 구간 전환을 사용했다. JPEG는 RAM에만 넣고 디스크에는 원본 참조와 해시만 쓴다.

| 열린 자료의 집계 | 현행 GP | IoU0.7 대조 |
|---|---:|---:|
| 대리 오류가 있는 구간에서 검수 요청 |73/77|74/77|
| 야간 대리 오류 구간에서 검수 요청 |40/40|38/40|
| 대리 오류가 없는 구간에서 검수 요청 |0/19|0/19|
| 야간 대리 오류가 없는 구간에서 검수 요청 |0/8|0/8|
| 전후 맥락을 포함한 고유 프레임 참조 |1,198|1,290|
| 대리 오류 프레임 참조 |684/740|727/740|

IoU 대조는 `1−추정 IoU`를 점수로 하고0.3 진입·0.27 이탈, 동일한2/3회 연속 판단과 버퍼를 적용한 **오프라인 가상 대조**다. 배포 정책이 아니며 동일 저장 예산 비교도 아니다. 현행 GP의 참조1,198장 중 대리 음성513장은 전후 맥락 등을 포함하므로 그 수를 오경보 건수로 세지 않는다. 나머지에는 양성684장·판단 유보1장이 있다.

이 자료의 캡처 간격은 약1.3초, 추론 지연은 재생에서0초로 가정했다. 현행 GP의75개 참조 구간 중73개는 캡처 조건 종료로 잘렸다. 정상 구간은19개뿐이고 교차로 정상 구간은0개다. **실제2Hz ROS 주행의 clip 오경보율이나 야간 안전성, 새 독립 검증 성적으로 해석하지 않는다.** 같은4개 위치의 날씨·시각 반복이다. [집계와 범위](reference_replay.json).

[구간 요청과 참조 프레임 그림](figures/01_reference_replay.png)은 서로 다른 저장 예산과 대리 음성의 맥락 보존을 함께 표시한다. [집계 그림 생성기](../../../scripts/experiments/visibility_cycle_20261130/render_reference_replay.py)는 공개 JSON만 읽어 PNG/SVG를 재생성한다.

## 교차로·야간의 대상 의미

현재 품질 GT는 Semantic의 white/yellow 합집합이다. 횡단보도와 정지선은 이 IoU의 정답에서 제외한다. 정지선은 인지모델의 별도 클래스이며, 그 위치에 white/yellow를 예측하면 품질 평가에서는 FP다. [정답 규약](../../contracts/support_aware_review_bundle_v1.md), [색상→클래스 코드](../../../src/quality_estimation/build_dataset.py).

열린 자료의 야간 예시에서는 실제 IoU0.582·예측 IoU0.745였고 GP 검수 점수1.029가 진입0.612보다 높았다. 예측 차선 픽셀 중 Semantic 횡단보도376픽셀·정지선408픽셀·자차6픽셀이었다. 단위는640×360 격자다. 축소 사진에서 보넷 부근으로 보였던 넓은 패치는 주로 정지선 영역이었다. 초기 시각 해석과 Semantic 정정을 함께 보존했다. 이 사례만으로 지리·환경 전체의 효과를 주장하지 않는다. [정정·수치](semantic_scope_case.json), [실제 그림](figures/02_night_semantic_scope.png).

따라서 교차로의 낮은 IoU를 모두 정상으로 제외하는 것도 적절하지 않다. **가시성 밖 차선, 관측 가능한 차선 누락, 클래스 혼동, RGB/GT 정합 의심을 나눠 검수**해야 한다. 환경별 기준을 낮추는 방법은 실제 오류까지 가릴 수 있다.

## 가시성 주석 도구

96개 캡처 조건에서 결과를 보지 않고 조건당 무작위1장씩 뽑고 순서를 섞었다. 독립 검수자가 같은 패킷을 사용할 수 있는 로컬 HTML 도구를 제공한다.

1. 인지 결과·GP 점수를 보기 전에 RGB와 전체 GT로 가까운 차선 가시성·정합을 기록한다. 보이지 않는 영역과 애매한 영역은 다각형으로 표시한다.
2. 첫 기록과 해시를 고정한 뒤 인지 결과를 열어 근거리 FN/FP·원거리만 저하되는지 기록한다.
3. JSON을 내보내고 Python 도구로 패킷·그림 해시, 단계 순서, 좌표와 주석을 검사한다. 서로 다른 검수자의 결과를 대조하고 불일치·불확실 항목을 남긴다.

HTML 파일과 이미지에 직접 접근하면 인지 결과를 미리 열 수 있으므로 절차적 블라인드다. 검수자 종류는 자기 선언이며 신원 인증이 아니다. 다각형은 검수 주석이고 학습 마스크로 자동 사용하지 않는다. 실제 근·원거리의 미터 단위나 동시 노출을 인증하지 않는다.

화면은 모델 평가 격자640×360이다. 얇은 차선·어두운 경계는 원본1280×720과 함께 확인해야 한다. 축소 화면에서 애매한 항목을 정상으로 확정하지 않는다. 원본 대응표는 생성된 로컬 `provenance.local.json`에 있다.

[참조 재생기](../../../scripts/experiments/visibility_cycle_20261130/replay_capture_monitor.py)는 RGB-only manifest의 시각·원본 해시·고정 예측을 받는다. GT와 시뮬 환경 필드를 받지 않고 원본→JPEG90의 입력 픽셀 일치를 확인한다. 참조 구간은 실제 녹화 clip과 다른 형식이며, 평상시 원본 미저장과 실제 G 기록 기능은 [앞선 실기 검증](../visibility_policy_20261130/native_G_recording.json)에서 확인한다.

**사람 정답은 현재0건이다.** 처음12개의 무작위 항목을 RGB/GT→인지 결과 순서로 살펴본 자동 분석 제안은 로컬에 따로 보존했으며 사람 합의·실패 정답·재학습 라벨로 사용하지 않았다. Chrome에서 다각형·단계 잠금·JSON 내보내기/불러오기·JavaScript/Python 해시 일치·변조 거부를 시험했다. [도구 생성·기능 검증](review_packet.json), [도구 화면](figures/03_visibility_review_UI.png).

```bash
PYTHONPATH=src:ros/src/data_collection/src:. python \
  scripts/experiments/visibility_cycle_20261130/build_visibility_review.py \
  --index /path/to/opened/registry/index.json --role development \
  --dense-pack /path/to/opened/dense/development.npz --data-root /path/to/data \
  --output /path/to/new_review_packet --opened-development

PYTHONPATH=src:ros/src/data_collection/src:. python \
  scripts/experiments/visibility_cycle_20261130/check_visibility_review.py \
  --packet /path/to/new_review_packet/packet.json \
  --annotations /path/to/reviewer_A.json --second-reviewer /path/to/reviewer_B.json \
  --output /path/to/new_agreement_report.json
```

기존 패킷·검증 보고서는 덮어쓰지 않는다. 원본 RGB는 복사하지 않고288개 축소 검수 이미지와 출처를 별도로 만든다. 로컬 자산 기록에 실행할 패킷과 제안 파일의 위치가 있다. [구현](../../../src/quality_estimation/visibility_label_qa.py).

시간 재생 도구는 [replay_capture_monitor.py](../../../scripts/experiments/visibility_cycle_20261130/replay_capture_monitor.py)다. `--frames`는 `session_id`, `sample_id`, `elapsed`, `requested_utc`, `image`, `sha256`, `input_pixel_sha256`, `prediction`만 받는 RGB 전용 JSONL이다. `prediction`은 추정 IoU·품질 scale·구간 하한/상한·검수 점수·3개 오류 점수·utility latent SD의7개 필드다. 모델/정책 정체성과 원본·정규화 픽셀을 검증하며 온라인 런치를 대체하지 않는다.

## 다음 판단에 필요한 것

예측을 가린 가시성/정합 검수 → 교차로 내부·진출부·표시 없음·근거리 FP 자료 보완 → 새 Cal/Dev에서 검수 정답과 기준 설정 → 새 확인 → 실제 연속 주행의 시간 동작 평가 순서다. 불확실한 관측을 정상으로 채워 GP를 학습하지 않는다. 환경 군집·BO는 이 기준이 준비된 뒤 지원량이 충분한 정상 참조를 조정하는 후보로 남긴다.

이번 추가 진단으로 앞선 미채택 결론을 뒤집거나 인지모델을 재학습하지 않았다. [검증](verification.json) · [파일 해시](manifest.json).
