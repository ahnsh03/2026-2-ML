# 검증한 배포 모델

현재 실행은 **final-cycle-20261129**, 인지 **m-v6-r2-20261128**, Q **GP49**, 오류 **RF49**다. 새 검수 번들 채택. 입력 순서·버전의 정본은 [실행 manifest](../../../models/online/current.json)와 그 번들이다. [11월29일 최종 결과](../../baselines/final_cycle_20261129/README.md)

팀원이 pull 후 현재 검증된 인지/검수 신원을 바로 실행하도록 inference 가중치와 번들만 포함한다. 원본·optimizer·전체 학습 원장은 외부 볼륨에 둔다. 인지 r2 체크포인트는 약2MB이며 기존 r2와 바이트까지 같다. [catalog](../../../models/catalog.json)와 [온라인 current](../../../models/online/current.json)가 버전 쌍의 정본이고 이전 reference도 보존한다.

```bash
PYTHONPATH=src python3 -m quality_estimation.active_perception
./scripts/online.sh start --seconds 600
```

현재 열 순서는 번들 manifest의 `quality_columns/error_columns`를 따른다. GP_only/RF_only는 고정 family 대조이며 시험 결과를 보고 primary로 교체하는 기능이 아니다. 이번3개 인지 재학습은 모두 Dev gate 실패로 배포하지 않았다.

40/50프로필은 [개발환경](../../guides/개발환경.md), 전체 재학습 조건은 [재학습 가이드](../../guides/인지모델_재학습과_갱신판정.md), 이전 배포 근거는 [11/28 확인](../../baselines/scene_cycle_20261128/confirmation/README.md)에 있다. 실제40GPU 재현은 팀원 담당이다.

`examples/`는 실행용 RGB 예제이며 전체 데이터셋이나 GT를 포함하지 않는다. TwinLiteNet+ [MIT 고지](../../../models/LICENSE.upstream)를 보존한다. 공개 bundle은 추론용이며31,121장 full replay 원장을 생략한 추가학습을 시작하는 자료가 아니다.

현재 primary/GP_only/RF_only 세 번들은 [실제5070Ti의 RGB1장 소프트웨어 확인](../../baselines/final_cycle_20261129/reports/packaged_family_smoke.json)도 통과했다. 정확도·선별 성적을 추가한 시험은 아니다.
