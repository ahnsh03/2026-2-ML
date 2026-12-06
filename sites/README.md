# Lanes in Focus 초안 편집

이 브랜치(`lanes-in-focus-draft`)는 팀원이 기존 영어·한국어 초안을 손보는 곳이다. GitHub에서 파일을 편집할 때는 상단 브랜치 이름을 확인한다. 초안용 커밋은 이 브랜치에 저장하고, 팀원끼리 PR을 쓸 때도 대상 브랜치(base)를 `lanes-in-focus-draft`로 고른다. 새 프로젝트 페이지 CURVE는 [main](https://github.com/ahnsh03/2026-2-ML/tree/main)에서 진행한다.

| 버전 | 편집할 파일 | 미리보기 주소 |
|---|---|---|
| 영어 초안 | [본문](lanes-in-focus/dist/index.html) · [스타일](lanes-in-focus/dist/style.css) | `http://127.0.0.1:8001/` |
| 한국어 초안 | [본문](lanes-in-focus-ko/dist/index.html) · [구조도](lanes-in-focus-ko/dist/pipeline.html) · [스타일](lanes-in-focus-ko/dist/style.css) | `http://127.0.0.1:8002/` |

### 기존 작업과 별도 폴더에서 편집하기

새 폴더에 초안을 받을 때는 아래 명령을 사용한다. 두 사이트의 파일만 내려받아 편집할 수 있다.

```bash
git clone --filter=blob:none --sparse --single-branch --branch lanes-in-focus-draft https://github.com/ahnsh03/2026-2-ML.git lanes-in-focus-draft
cd lanes-in-focus-draft
git sparse-checkout set sites/lanes-in-focus sites/lanes-in-focus-ko
```

초안 폴더 루트에서 편집할 언어의 명령을 실행한다. 두 사이트를 함께 보려면 터미널을 각각 연다.

```bash
python3 -m http.server 8001 --bind 127.0.0.1 --directory sites/lanes-in-focus/dist
python3 -m http.server 8002 --bind 127.0.0.1 --directory sites/lanes-in-focus-ko/dist
```

브라우저에서 해당 주소를 새로고침하면 로컬 변경이 보인다. 위와 같이 복제한 폴더에서는 검토한 파일만 커밋하고 `git push origin lanes-in-focus-draft`로 팀에 공유한다. 기존 공개 사이트는 별도의 게시 주소를 사용한다.
