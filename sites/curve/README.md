# CURVE 웹 작업 디렉터리

팀의 메인 영어 프로젝트 페이지 작업 위치는 `main` 브랜치의 `sites/curve/`다. [페이지 준비 문서](../../docs/project-page/README.md)에서 목차와 본문을 정하고 [근거 색인](../../docs/project-page/evidence.md)에서 수치와 그림의 출처를 확인한다.

| 경로 | 역할 |
|---|---|
| [docs/project-page](../../docs/project-page/) | 합의한 연구 범위와 근거 색인. 실험별 원본은 기존 `docs/baselines/`와 `docs/experiments/`에서 관리한다. |
| [sites/curve/dist](dist/) | GitHub Pages용 정적 파일 위치. 제작 시 `index.html`과 공개할 그림·스타일을 두고 이 디렉터리를 기준으로 상대경로를 쓴다. |
| [sites/curve/demo](demo/) | 본문 확정 후 보조자료를 검토할 때 사용하는 조사 메모. |

팀원이 기존 영어·한국어 초안을 편집하는 곳은 [lanes-in-focus-draft 브랜치](https://github.com/ahnsh03/2026-2-ML/blob/lanes-in-focus-draft/sites/README.md)다. 그 브랜치의 변경은 초안에서 공유한다. `main`에 남아 있는 [영어판](../lanes-in-focus/README.md)과 [한국어판](../lanes-in-focus-ko/README.md)은 기존 공개 주소와 실험 기록에서 사용하는 스냅샷이다.

CURVE의 첫 HTML을 추가한 뒤에는 저장소 루트에서 다음 명령으로 로컬 미리보기를 열 수 있다. 주소는 `http://127.0.0.1:8000/`이다.

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory sites/curve/dist
```

향후 GitHub Pages를 연결할 때는 프로젝트 하위 경로 `/2026-2-ML/`에서 정적 파일이 열리도록 한다. 기존 팀 문서가 들어 있는 `docs/` 대신 GitHub Actions에서 위 정적 출력만 배포 대상으로 지정할 수 있다. [GitHub Pages 배포 원본 설정](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)
