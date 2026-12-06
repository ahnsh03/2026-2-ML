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

첫 그림은 13시에 촬영한 맑은 교차로, 맑은 진입로, 같은 진입로의 폭풍우 장면을 비교한다. 선택한 장면마다 원본 카메라 영상, 기본 m-v6 추론, 시뮬레이터 정답을 순서대로 표시한다. 원본 식별자와 재현 방법은 [근거 색인](../../docs/project-page/evidence.md)에 있다. 상단 Dataset samples 링크는 별도로 공개한 12장 고정 샘플을 가리킨다.
