# Lanes in Focus · 한국어 r4

`main`의 이 디렉터리는 기존 공개본의 경로다. 초안을 수정할 때는 [팀원용 초안 브랜치](https://github.com/ahnsh03/2026-2-ML/blob/lanes-in-focus-draft/sites/README.md)를 사용한다. 메인 프로젝트 페이지는 [CURVE](../curve/README.md)에서 준비한다.

[공개 한국어 사이트](https://raw.githack.com/ahnsh03/2026-2-ML/main/sites/lanes-in-focus-ko/dist/index.html)

현재 한국어판은 r4·2,160장 평가와 대응하는 GP/RF 검증을 설명합니다.
기존 영어판의 디자인과 섹션 구성을 유지하고, 처음 읽는 사람에게 맞춰 한국어로 설명합니다.
12개 고정 RGB·GT·r3/r4 예측 예시와 데이터 선별 방식별 실제 시간대 구성 비교를 포함합니다.
ROS 시연 영상·미디어 제어 코드·부록 영상 링크는 제거했습니다.
선택 원본 예시는 로컬에 없어 확인된 집계를 사용하며, 평가 이미지를 선택 사례로 대신 표시하지 않습니다.
이전 v6의 432장 희소 환경 통제 실험은 별도 탭에 범위와 한계를 표시합니다.

`dist/assets/r4/provenance.json`에 원본 커밋·그림·근거 자료 해시·출처를 기록합니다.
과학적 이미지는 원본 그대로 복사했으며, 비교 점수는 원본 frame index에서 읽습니다.
9영역 도식은 RGB 위에 고정 영역 마스크의 주요 외곽선을 SVG로 표시합니다.
와이퍼의 작은 경계 조각은 표시에서 제외했으며 실제 영역 마스크는 바꾸지 않았습니다.

빌드 없이 `python3 -m http.server 8000 --directory dist`로 확인할 수 있습니다.
호스팅 설정은 `.openai/hosting.json`에 있습니다. 영어 사이트는 이 작업에서 변경하지 않았습니다.
