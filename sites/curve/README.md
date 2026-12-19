# CURVE 논문형 페이지 (레거시)

현재 [프로젝트 페이지](https://ahnsh03.github.io/2026-2-CURVE/showcase/)는 [별도 디렉터리](../lanes-in-focus/README.md)에서 관리한다. 이 디렉터리에는 기존 링크와 실험 자료를 보존하기 위해 [레거시 논문형 페이지](https://ahnsh03.github.io/2026-2-CURVE/paper/)의 소스를 유지한다. [근거 색인](../../docs/project-page/evidence.md)에서 수치와 그림의 출처를 확인할 수 있다.

| 경로 | 역할 |
|---|---|
| [docs/project-page](../../docs/project-page/) | 합의한 연구 범위와 근거 색인. 실험별 원본은 기존 `docs/baselines/`와 `docs/experiments/`에서 관리한다. |
| [sites/curve/dist](dist/) | 빌드 없이 게시하는 레거시 페이지. [본문](dist/index.html), [스타일](dist/style.css), 공개 이미지와 글꼴을 포함한다. |
| [sites/curve/demo](demo/) | 본문 확정 후 보조자료를 검토할 때 사용하는 조사 메모. |

[한국어 실험 요약](dist/results/independent/brief-ko.html)은 2026년 12월 8일의 교정 GT 독립 실험 12건을 정리한 인쇄용 자료다. 차선 IoU 추정 오차, 검수 결과, 재학습 성능과 라벨 교정 사례를 담고 있다.

저장소 루트에서 다음 명령으로 로컬 미리보기를 연다. 주소는 `http://127.0.0.1:8000/`이다.

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory sites/curve/dist
```

GitHub Pages의 기본 주소와 `/curve/`, `/team/`은 프로젝트 페이지로 연결된다. 기본 주소에서 레거시 페이지에만 있는 섹션을 가리키는 링크는 `/paper/`로 연결하며 쿼리도 전달한다.

게시할 때는 소스 저장소 루트에서 `python3 sites/stage_pages.py /path/to/gh-pages-checkout`을 실행한다. 최신 `gh-pages` 체크아웃에 두 사이트와 이전 주소의 연결 파일을 배치한다. 이전에 공유한 이미지·영상·CSV는 기존 주소에서도 열 수 있도록 배포 브랜치에 보존한다. 같은 명령에 빈 미리보기 디렉터리를 주고 그 폴더에서 `python3 -m http.server`를 실행하면 두 버전의 경로를 함께 확인할 수 있다.

Motivation에서는 여섯 장면의 원본 RGB와 m-v6 예측을 먼저 비교한다. 검수 여부를 고른 뒤 GP가 어떤 프레임을 골랐는지 확인하고 정답 마스크와 대조할 수 있다. Cloudy dawn과 Cloudy dusk에서는 날씨가 똑같이 흐려도 한 장면은 검수가 필요하고 다른 장면은 보류할 수 있었던 이유를 볼 수 있다. Results의 이전 실험 상세에서는 같은 교차로 예측에 원본·교정 라벨을 번갈아 적용한다. [프레임별 근거](dist/results/independent/scene-decisions.json) · [선별과 라벨 검수 근거](../../docs/project-page/evidence.md#신규-장면-선별과-기존-라벨-검수)

Results의 [차선 예측 비교](https://ahnsh03.github.io/2026-2-CURVE/paper/#lane-comparison)는 30 m 고정 시험의 같은 RGB에서 실제 B0(`15000-30M-BASE`)와 `20480-MV6-CUM-GP-R3-s18000`를 대조한다. 두 모델은 서로 다른 학습 계보에 속한다. 여섯 장면은 개선 폭과 눈에 보이는 오류 유형을 기준으로 골랐다. [장면별 기록](retraining-scenes.json)에 시험 목록과 가중치 해시, 프레임 ID, 두 모델의 TP·FP·FN을 담았다. B0는 고정 시험의 저장된 예측을 사용했고, GP 모델은 같은 입력에서 재추론했다. 흰색·황색 차선을 합쳐 같은 30 m 유효 마스크에서 채점하고, 색을 겹쳐 그릴 때도 같은 영역을 사용한다. 아래 렌더링 명령이 장면별 점수와 설명을 갱신한다.

대표 시연의 공개용 끝 화면은 두 페이지의 마지막 영어 자막과 같은 문구를 사용한다. 자막 원본은 각 사이트의 `assets/monitor/straight-drive.vtt`다. 두 끝 자막을 맞춘 뒤 저장소 루트에서 `python3 sites/curve/render_monitor_ending.py`를 실행한다(FFmpeg의 drawtext, H.264, VP9와 DejaVu Sans 필요). 원본 MP4와 촬영 기록의 해시를 확인해 별도의 `straight-drive-review` 배포용 MP4·WebM을 만든다. 원본 HUD, JPEG, 촬영 기록과 재현용 시점은 보존한다.

## 실험 수치 갱신

레거시 페이지의 첫 화면과 본 결과는 30 m 평가를 사용한다. [검수 원장](dist/results/range30/independent_selection.csv)은 B0를 고정한 15,000장 × 3묶음의 독립 선별이고, [재학습 점수](dist/results/range30/fixed_test_models.csv)는 각 방식이 자기 모델을 이어 학습한 R3까지의 고정 시험이다. [환경별 원수치](dist/results/range30/fixed_test_18_environments.csv)에서 GP3와 RD3 차이를 구해 히트맵을 그린다. 세 시간대에 같은 가중치를 준다. [30m 렌더러](render_range30.py)는 아래의 기존 렌더링 명령에서 함께 실행된다.

공개 CSV는 워크스페이스의 `outputs/curve_30m_independent_r4_20261209/results/`에 있는 동명 파일에서 독립 세 묶음과 B0~R3을 가져왔다. 누적 선별·추정 오차는 `outputs/b0_40m_rd_gp_30m_15k_20261209/results/`의 `selection_audit.csv`, `quality_prediction.csv`다. R4 및 전체 후보 재선별 후속 실험은 본표 범위 밖이다.

[재학습 시간](dist/results/range30/retraining_time.csv)은 30 m 실험의 각 모델 `steps.jsonl`에 기록된 마지막 10,000스텝을 시작부터의 평균 `steps_per_second`로 나눈 값이다. RD·GP 6개 로그가 모두 1스텝부터 10,000스텝까지 이어지는지, 각 체크포인트가 같은 실험의 `complete.json` 해시와 일치하는지 확인했다. GPU와 PyTorch 버전은 같은 실행의 `checks/execution.json`에 기록돼 있다. 시간 집계는 기존 B0 이후의 인지모델 재학습 루프에 한정한다.

이전 네 기법의 비교 근거는 [교정 GT 독립 12건](../../docs/project-page/independent-study.md)이다. [공개 자료 디렉터리](dist/results/independent/)에 선별·학습·시간대·선택 구성 CSV가 있다. [study.json](dist/results/independent/study.json)에는 공개 파일 및 원 실험 릴리스의 SHA-256, 분할과 사례 출처가 있다. 12월 5일 `results/round-1.*`은 기존 공유 링크의 기록이다.

1. 팀 작업 디렉터리에서 `outputs/three_round_corrected_20261207/results/_SUCCESS`와 `release.json` 해시를 대조한다. 공개한 `perception.csv`에는 10,000스텝 중간본도 있으므로, 결과 비교에는 18,000스텝 행만 쓴다. 렌더러는 파일 해시, 회차·방식 12개, 예산을 확인하고 요약표와 SVG를 다시 만든다.
2. 저장소 루트에서 `python3 sites/curve/render_results.py`, 이어서 `python3 -m unittest discover -s sites/curve -p 'test_render_results.py'`를 실행한다(Matplotlib 필요). 결과는 HTML에 미리 렌더링돼 자바스크립트 없이도 읽고 내려받을 수 있다. 팀 문서와 한국어 웹 요약은 같은 결과 원장을 인용한다.
3. 누적 0·1단계는 시작 모델과 독립 1회차를 재사용한다. 후속 공개 시 `outputs/cumulative_corrected_20261208/results/`의 검증 계보에서 방식별 부모 가중치, 4,096개 선택, 최종 시험과 체크포인트를 대조한다. 확인된 누적 결과만 단계표에 추가한다. 독립 결과표 및 개발 파일럿은 보존한다.

누적 실험이 확정됐을 때 공식 결과의 `final_audit.json`과 `cumulative.csv`를 공개 자료 폴더에 각각 `cumulative-final-audit.json`, `cumulative-endpoints.csv`로 넣고 같은 렌더러를 실행한다. 두 파일이 없는 동안은 공유 1단계 뒤의 수치를 비운다. 다음 배포에 맞춰 [발표 문구 원본](../../docs/project-page/independent-study.md)의 해석과 검증 시점을 갱신한다. 한국어 웹 요약은 결과 원장에서 생성한다.

내부 인쇄본이 필요하면 결과 렌더러를 실행한 뒤 `python3 sites/curve/print_brief.py /tmp/curve-study.pdf`로 로컬 PDF를 만든다(Playwright와 Chromium 사용). PDF의 자료 링크는 공개 GitHub Pages 주소를 사용한다. 한글 시스템 글꼴이 없는 환경에는 Google Fonts의 Noto Sans KR에서 공개 본문·발표 문서의 글자를 추린 WOFF를 제공한다. [원본 폰트와 라이선스](https://github.com/google/fonts/tree/main/ofl/notosanskr) · [동봉한 라이선스](dist/assets/noto-sans-kr-license.txt)



누적 결과 영역은 RD20 추가 실험을 보여 준다. 두 사이트의 `results/rd20-rounds.csv`는 RD20의 회차·시간대별 원수치이고, `results/cumulative-rd-follow-up.csv`에는 실험 조건과 GPr3 참조값이 있다. 레거시 페이지의 그래프와 표는 기존 `render_results.py` 명령으로, 프로젝트 페이지에 보관된 이전 RD20 그래프 파일은 저장소 루트에서 `python3 sites/curve/render_rd20.py`로 재생성한다.

## 최종 발표의 품질 추정 근거

이전 네 기법의 비교에서 품질 추정 그림은 새 주행 40,937장의 예상·실측 IoU 밀도다. `quality-diagnostics.csv`, `quality-density.csv`, `quality-by-road.csv`는 공개한 점수·라벨·분할별 과거 학습 ID로 재생성할 수 있다. 입력 경로와 명령은 [실험 배포 안내](../../docs/experiments/controlled-202612/README.md)에 있다. 공개 수치가 바뀔 때 이 세 파일과 `study.json`에 기록한 해시를 함께 검토한다. 연구실 발표에는 [8분 영어 대본과 편집용 PowerPoint](../../docs/project-page/final-presentation.md)를 사용한다.

[누적 12개 평가 지점](dist/results/independent/cumulative-endpoints.csv)과 [부모·가중치 검증](dist/results/independent/cumulative-final-audit.json)을 공개했다. 학습 입력을 다시 만드는 과정과 원래 검증기의 사본 실행 범위는 [배포 검증본](../../scripts/experiments/cumulative_corrected_20261208/results/README.md)에 있다.
