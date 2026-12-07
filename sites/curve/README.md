# CURVE 웹 작업 디렉터리

팀의 영어 프로젝트 페이지 [CURVE](https://ahnsh03.github.io/2026-2-ML/)의 소스는 이 디렉터리에 있다. [페이지 준비 문서](../../docs/project-page/README.md)에서 목차와 본문을 정하고 [근거 색인](../../docs/project-page/evidence.md)에서 수치와 그림의 출처를 확인한다.

| 경로 | 역할 |
|---|---|
| [docs/project-page](../../docs/project-page/) | 합의한 연구 범위와 근거 색인. 실험별 원본은 기존 `docs/baselines/`와 `docs/experiments/`에서 관리한다. |
| [sites/curve/dist](dist/) | 빌드 없이 게시하는 영어 초안. [본문](dist/index.html), [스타일](dist/style.css), 공개 이미지와 글꼴을 포함한다. |
| [sites/curve/demo](demo/) | 본문 확정 후 보조자료를 검토할 때 사용하는 조사 메모. |

팀원이 기존 영어·한국어 초안을 편집하는 곳은 [lanes-in-focus-draft 브랜치](https://github.com/ahnsh03/2026-2-ML/blob/lanes-in-focus-draft/sites/README.md)다. 그 브랜치의 변경은 초안에서 공유한다. `main`에 남아 있는 [영어판](../lanes-in-focus/README.md)과 [한국어판](../lanes-in-focus-ko/README.md)은 기존 공개 주소와 실험 기록에서 사용하는 스냅샷이다.

저장소 루트에서 다음 명령으로 로컬 미리보기를 연다. 주소는 `http://127.0.0.1:8000/`이다.

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory sites/curve/dist
```

GitHub Pages의 배포 원본은 `gh-pages` 브랜치의 루트다. 공개할 버전을 커밋한 뒤 저장소 루트에서 `git subtree push --prefix=sites/curve/dist origin gh-pages`를 실행하면 정적 사이트 파일만 갱신된다.

첫 그림은 13시에 촬영한 맑은 교차로, 맑은 진입로, 같은 진입로의 폭풍우 장면을 비교한다. 선택한 장면마다 원본 카메라 영상, 기본 m-v6 추론, 시뮬레이터 정답을 순서대로 표시한다. 교차로의 세 번째 열에서 유도 점선을 다시 분류한 검수 라벨로 전환할 수 있다. 원본 식별자와 재현 방법은 [근거 색인](../../docs/project-page/evidence.md)에 있다. 첫 그림을 교체한 뒤에는 `python3 sites/curve/prepare_scene_previews.py`를 실행한다(Pillow 필요). 미리보기는 장면당 원본을 한 번 받고 차선이 달라진 픽셀만 덧그린다. 스크립트는 합성 결과가 원본 PNG와 픽셀 단위로 일치하는지 확인한다. 사진을 누르면 원래 PNG가 열린다. 상단 Dataset 단추는 공개된 12장 고정 샘플과 전체 릴리스 준비 상태를 안내한다.

## 실험 수치 갱신

공개 [1회차 집계](dist/results/round-1.json)는 초록 요약, 검수 장수와 시간대 구성, 무작위 대비 IoU 차이, 모델별 원점수와 24시간 그래프의 원본이다. 초록은 번호가 가장 높은 공개 회차의 관측을 보여준다. 방문자는 각 회차의 재학습 결과 아래에서 이 JSON과 검증 점수 CSV를 받을 수 있다. 각 선별 방법의 무작위 대비 차이 그래프는 SVG로도 내려받을 수 있다. CSV의 각 행은 도로군·모델·분모 및 집계 방식을 표시한다. 시각별 행은 0~23시 값을 가지며, 도로군 전체 및 기존 카메라 행의 시각은 비워 둔다. 팀 원자료와 집계 필드는 [근거 색인](../../docs/project-page/evidence.md)에서 대응시킨다.

1. 다음 회차가 확정되면 같은 구조의 `dist/results/round-2.json`, `round-3.json`에 실제 장수·예산·방법별 결과와 원자료 해시를 넣는다. `title`에 개발 또는 재현 회차를 적고 `interpretation`에는 그 회차의 관찰과 한계를 적는다. 새 비교 방법은 `review`와 `condition_balanced_lane_iou`에 원자료와 같은 키 순서로 추가한다. 기존 환경 성능은 `historical_retention.pooled_lane_iou`에 기록한다. 같은 검증 도로의 시각별 값이 있으면 `clock_hourly_lane_iou.scores`에 0시부터 23시까지 순서대로 넣고, 없으면 이 항목은 생략한다. 고정 검증 프레임 비교는 선택 항목인 `frame_examples`에 둔다. 사진을 추가할 때 원본 식별자, 각 모델의 체크포인트 해시, TP·FP·FN과 오버레이가 같은 프레임을 가리키는지 대조한다. 사진 근거가 없는 회차는 이 항목을 생략한다. 데이터 수집 목표는 실측과 별도로 관리한다.
2. 저장소 루트에서 아래 명령을 실행한다. Python과 Matplotlib가 필요하다. 스크립트는 공개 집계만 읽어 회차별 SVG를 생성하고 `index.html`의 초록·방법 사례·검수·재학습 영역을 갱신한다. 방법 절에는 `selected_example`이 있는 가장 최근 회차에서 실제 선별된 사례 하나를 표시한다. 무작위 대비 IoU 차이는 공개 회차와 선별 방법 전체에서 같은 척도를 사용한다. 방법이 여러 개이면 독자가 GP·OLS·RF 등 측정된 방법을 전환할 수 있고, 회차가 여러 개이면 각 결과 절 상단에서 회차를 고를 수 있다. 웹 브라우저와 배포 서버에는 별도 빌드 도구가 필요 없다.

   ```bash
   python3 sites/curve/render_results.py
   python3 -m unittest discover -s sites/curve -p 'test_render_results.py'
   ```

3. 재현 회차의 해석, 표본과 시드, 연구 상태, 최종 시험 여부에 맞춰 생성 영역 밖의 본문을 편집한다. 프레임 IoU는 개별 장면 또는 라벨이 바뀔 때 해당 마스크로 재계산한다. 교차로는 원본과 검수본의 수치를 모두 기록한다. 로컬에서 장면 선택, 표와 집계 링크를 확인한 뒤 위의 Pages 배포 명령을 사용한다.
