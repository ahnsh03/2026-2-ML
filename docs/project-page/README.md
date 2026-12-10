# CURVE 프로젝트 페이지 준비

[12월 9일 최종 발표 쪽별 검토](../presentations/final/) · [기존 8분 발표 구성안](final-presentation.md) · [모델 가중치와 재현 방법](../experiments/controlled-202612/README.md)

**CURVE — Curating Unlabeled Road Video to Enhance Lane Detection**

처음 방문한 사람이 답할 질문은 “모아 둔 주행 영상 중 어느 장면에 먼저 정답을 붙일까?”다. 연구 대상은 전방 카메라 영상의 흰색·노란색 차선 인식이다. 목표는 정답 없이 검수 후보를 고르고, 나중에 정답을 연결해 모델을 재학습하고, 별도 도로에서 얻은 결과로 다음 갱신을 결정하는 데이터 플라이휠이다.

## 성과발표회 포스터와 5분 발표

> CURVE found 2.47× as many frames with critical lane errors as random sampling at the same review budget. Its advantage in lane IoU reached 5.20 percentage points in the baseline’s four weakest conditions, more than twice the overall average gap. With task-specific error monitors, the same feedback loop could support other segmentation tasks and end-to-end driving models.

포스터와 5분 발표의 오류 발견 배수는 **2.47×**로 통일한다. 검증한 대상은 MORAI의 차선 분할이다. 다른 영상 분할과 엔드투엔드 주행은 과제별 오류 감지기와 독립 검증이 필요한 응용이다. 실도로·실차에서의 성능과 검증 일정은 확정되지 않았다. 기존 8분 연구 발표의 대본과 시간 배분은 별도로 관리한다. [8분 연구 발표](final-presentation.md)

**발표 전 점검**

- 검수 그래프에는 후보 61,417장과 **방법별 검수 12,288장**을 적는다. 11,907 ÷ 4,827이 2.47×의 근거다. 100장당 97장과 39장은 반올림값이다. 별도 30 m 선별 실험(45,000장 중 방법별 9,000장)의 2.75×는 해당 비교를 소개하는 연구 자료에만 실험명을 붙여 쓴다. [전체 프레임 검수](../../sites/curve/dist/results/independent/selection.csv) · [30 m 검수](../../sites/curve/dist/results/range30/independent_selection.csv)
- 재학습은 같은 초기 모델에서 방법별 **3,000장씩 3회 추가 학습**한 결과다. 같은 2,160장에서 18환경 평균 차이는 +2.49%p다. 포스터·A6은 초기 IoU 하위 4환경을 고정한 +5.20%p, 본문 12쪽은 초기 IoU 순 3등분 중 하위 6환경의 +5.32%p를 쓴다. 이 시험에서 하위 6개가 야간 6개와 일치했다. 체크포인트마다 다시 고른 하위 4환경의 +5.12%p는 별도 연구 지표다. 야간 일반이나 모든 환경으로 확대하지 않는다. [환경별 점수](../../sites/curve/dist/results/range30/fixed_test_18_environments.csv)
- 28개 특징은 본문에서 영상 특징 10개, 예측 통계 14개, 픽셀 불확실성 1개, 근·원거리 차이 3개로 설명하고 세부 근거는 A2에 둔다. 5분 발표에서는 보닛 반사의 추정 12%와 실측 5% 대조를 생략한다. 기술 자료에는 실측 IoU 사례와 재현 조건을 유지한다.
- 예산의 단위를 검수 프레임 수 또는 추가 학습 이미지 수로 표시한다. 작업 시간·인건비·금액 절감률은 측정하지 않았다. 수집 총량 163,370장에 재사용한 후보 45,000장과 고정 시험 2,160장을 더하지 않는다. [집계와 실험 설계](../experiments/study-index/README.md)
- 포스터 QR과 발표 링크를 용도별로 열어 본다. [프로젝트 메인](https://ahnsh03.github.io/2026-2-ML/showcase/) · [인지 결과 비교](https://ahnsh03.github.io/2026-2-ML/showcase/#frames) · [연구 세부 자료](https://ahnsh03.github.io/2026-2-ML/paper/)

## 팀 작업의 진입점

| 할 일 | 사용할 위치 |
|---|---|
| 모니터 우측·하단의 점수와 실제 저장 상태 읽기 | [화면 항목과 운영 진단 해설](monitor.md) |
| 첫 화면의 연구 질문과 논문형 목차 검토 | [절별 시각 자료, 선택 근거와 회차별 갱신안](outline.md) |
| 이번에 적용한 사진·영상·그래프의 근거와 갱신 기준 확인 | [레퍼런스와 CURVE의 편집 결정](references.md) |
| 검수·라벨링 부담, 검수 수율, 재학습 효과를 설명할 자료 찾기 | [실험별 수치와 자료 원본](evidence.md) |
| 현재 개발 범위, 결과와 한계 확인 | [팀 문서 시작점](../README.md) · [실험 목차](../experiments/README.md) |
| CURVE Paper · 논문형 페이지 편집 | [소스와 미리보기 안내](../../sites/curve/README.md) · [공개 페이지](https://ahnsh03.github.io/2026-2-ML/paper/) |
| CURVE Showcase · 시각 중심 페이지 편집 | [소스와 미리보기 안내](../../sites/lanes-in-focus/README.md) · [공개 페이지](https://ahnsh03.github.io/2026-2-ML/showcase/) |

## 합의한 설명 방향

- **검수와 라벨링의 차이부터 설명한다.** 검수는 예측을 확인할 장면을 고르고 살펴보는 일이다. 차선 분할 라벨링은 영상의 어느 픽셀이 차선인지 정답 마스크를 만드는 일이다. 예를 들어 초당 30프레임 영상 한 시간에는 108,000장이 쌓인다. 비슷한 연속 장면이 많고 그중 어느 장면에서 모델이 차선을 놓쳤는지는 촬영만으로 알기 어렵다.
- **서로 다른 두 질문에 답한다.** “같은 수를 볼 때 오류 장면을 얼마나 찾았나?”에는 검수 결과를, “그 장면으로 학습하면 다른 도로에서도 좋아지나?”에는 동일 학습 예산 대조와 별도 평가 결과를 쓴다. 실제 절약한 작업 시간·비용을 주장하려면 그에 해당하는 측정이 필요하다.
- **데이터 흐름을 끝까지 보여준다.** 주행 중 관찰기가 품질을 추정해 사건 클립을 기록한다. 정답 연결, 데이터 편입, 학습, 다음 버전의 성능 확인은 오프라인 작업이다. 시연에서는 GP로 선별한 자료로 세 번 누적 학습한 차선 모델과 그 출력에 보정한 GP가 실제 클립을 저장한다. [온라인 및 오프라인 범위](../guides/온라인_연결과_최종제출.md)

## 발표와 공개본

1. **독립 3회.** 같은 m-v6에서 각 묶음을 학습한 결과와 단계별 검수 예산은 [발표용 비교표와 영어 문장](independent-study.md)에 있다. 별도 도로에서 RF가 평균 67.07%, 무작위가 64.82%였다. [독립 비교 그림](../../scripts/experiments/cumulative_corrected_20261208/results/independent_table.png)
2. **누적 실험.** [단계별 누적 표](https://ahnsh03.github.io/2026-2-ML/paper/#cumulative)의 시작 모델과 1단계를 독립 실험과 공유한다. 2·3단계는 각 방식의 직전 모델에서 이어갔다. 공통 시험 2,160장에서 마지막 GP의 차선 IoU는 69.09%, 무작위는 68.64%였다. [수치 갱신 절차](../../sites/curve/README.md#실험-수치-갱신)
3. **시연과 원자료.** 모니터 영상은 실제 기록 과정, 맑은 교차로는 라벨 검수의 의미를 보여준다. 라벨 오류 사례는 인지모델의 실패 사례와 구분한다. [장면의 원본과 기록](evidence.md) · [시연 화면 해설](monitor.md)

## 전체 데이터셋 공개

전체판은 `MORAI-Dataset/`의 디렉터리 구조를 그대로 사용한다. 2026년 12월 9일 기준 폴더 안의 파일 크기 합계는 **1,291,556,190,272바이트(약 1.29 TB)**다. 같은 내용을 가리키는 하드링크도 경로별로 집계했다. Paper와 Showcase는 Google Drive 링크에 이 용량을 표시한다. 실험에 쓴 파일은 전체판의 `START_HERE.txt`와 `releases/`에서 찾을 수 있다. [전체판 Google Drive 폴더](https://drive.google.com/drive/folders/1XQLaabY1dqrUProImYvyRLaRusKkHM_3?usp=drive_link)

최초 수집 목표 61,440장 중 교정 실험에 사용한 후보 RGB 61,417장과 최종 시험 2,160장을 구분하고, 별도 고정 검증 1,260장은 재현에 사용할 분할로 명시한다. 각 회차의 `candidate_rgb.jsonl`에는 선별 입력을 두고, GT·날씨·시각은 선별 후 동일 ID로 `evaluation_join.jsonl`과 연결한다. 배포 README에는 분할별 파일과 크기, 해시, 이용 조건, 시뮬레이터 원본 라벨의 알려진 교차로 점선 문제를 적는다. 이후 보정본은 별도 버전과 변경 기록으로 구분한다.
