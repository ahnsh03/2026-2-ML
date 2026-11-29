# 온라인 통합과 최종 제출

현재 실행은 **final-cycle-20261129**, 인지 **m-v6-r2-20261128**, Q **GP49**, 오류 **RF49**다. 새 검수 번들 채택. 입력 순서·버전의 정본은 [실행 manifest](../../../models/online/current.json)와 그 번들이다. [11월29일 최종 결과](../../baselines/final_cycle_20261129/README.md)

현재 온라인은 **26R1 ROS RGB observer**다. 기본 입력 약20Hz, 품질 추론 최대1Hz, clip JPEG 최대10Hz다. 실제 속도는 수신/처리 counters와 latency로 보고한다. observer는 차량 명령을 내지 않는다. 수동 휠 주행과 함께 실행할 수 있으며 별도 `conditions`는 날씨/시각만 바꾸고 복구한다. 연구용 저속 자동 주행 helper는 별도 차량 제어 코드이므로 사람이 운전할 때 동시에 실행하지 않는다.

이번 실제5070Ti의10분 정차 환경 스윕 세션은 수신 **11,231**, 추론 **551**, event clip **13개**다. exact replay는 원래 처리 ID·batch·feature dtype/값·예측·선별과 코드/모델/하드웨어 신원을 비교한다. GameWheel 모드는 관측했지만 P→N 변화와 미세 이동이 관찰기 없는 대조에서도 재현돼 지속 정차 검증은 보류했다. 사람이 브레이크/휠을 조작한 실기 시험은 후속이다. 별도4개 저속 링크 주행은161프레임/4클립이며4트리거 중3개가 steady-drive 구간,1개가 전환 구간에 있었다. 실제 RTX40 재현은 장원태 담당이다.

```bash
./scripts/online.sh bridge
./scripts/online.sh start --seconds 600
./scripts/online.sh status
./scripts/online.sh stop
./scripts/online.sh export
./scripts/online.sh replay
```

상세 설정·카메라 연결·clip 제한과 실패 점검은 [온라인 녹화 실행](../../guides/온라인_녹화_실행.md)을 따른다. `export/replay`는 마지막 종료 세션을 자동 선택한다. pre5/post10초·최대30초·RAM32MiB·총2GiB·디스크20GiB여유,2연속/30초 cooldown 조건이다. 시작/종료 경계에서는 pre/post가 부분적으로만 있을 수 있으며 receipt의 실제 길이를 사용한다.

## 12월4일 내부 완료물

영어 프로젝트 페이지에는 문제·9영역/RGB→Q·검수→GT→재학습 구조, 같은 예산 대조, 성능 향상/미채택 결과, 실제 시연 영상, 모델/코드/근거 링크와 한계를 담는다. 낮은 IoU=물리 실패, σ=실패 확률, 군집=완전한 날씨 발견, 선별 가치 향상=재학습 향상을 주장하지 않는다.

안승현은 통합/최종 수치와 시연, 손재호는 가시성·FP/FN 사례/영어 웹페이지·캡션, 장원태는40실기 exact runtime 재현과 불확실성/환경 설명을 맡는다. 새 기능보다 결과 검증과 제출물 완성을 우선한다. 영어8분 발표12/9, 영어 public page12/13이며 내부 마감은12/4다.

## 이전 기록

이전 설명·숫자·명령은 [11월29일 정리 전 가이드](../guides_20261129_before_final/README.md)에 원본/보존 해시와 함께 남겼다. 과거 수치는 현재 모집단에 재사용하지 않는다.

영어 페이지 작성은 [검증 수치와 방법의 영문 인계 초안](../../baselines/final_cycle_20261129/PROJECT_PAGE_BRIEF.md)에서 시작한다. 표의 모집단·미채택 대조·정차/주행 구분과 남은 검증을 유지한다.
