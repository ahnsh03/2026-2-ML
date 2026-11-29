# 원본 보존·역할 분리·특징과 정답

현재 실행은 **final-cycle-20261129**, 인지 **m-v6-r2-20261128**, Q **GP49**, 오류 **RF49**다. 새 검수 번들 채택. 입력 순서·버전의 정본은 [실행 manifest](../../../models/online/current.json)와 그 번들이다. [11월29일 최종 결과](../../baselines/final_cycle_20261129/README.md)

원본 RGB/Semantic/Depth/Instance와 요청/파일가용/상태 readback 시각, native 통신, 카메라 설정, 링크·날씨·시간·가중치·목표정책 해시를 보존한다. X/y·환경 히스토그램·선별 목록은 원본에 연결한 파생물이며 재가공 가능해야 한다. 데이터·출력·전체 row ledger는 Git 밖 실험 볼륨에 둔다.

이번 역할은 Adapt192조건(4도로), Dev48(2도로), Cal48(2도로), 확인144(3도로)다. 날씨6개와05/06/07/10/13/16/18/21시를 균등 수집했고 Dev/Cal은05/07/13/21시다. 평가 각 조건은3m 기하 thinning 후 deterministic spread8장이다. 선택에 GT/인지 결과를 쓰지 않는다. 품질 fit2,500에는 새Adapt 품질 전용1,152장을 넣고 모든 NN replay/선별은행과 ID·픽셀 중복을 검사한다.

도로 역할은 서로 분리하지만 같은 지도이며 원래 인지학습 위치와 가깝다. 새 도시/완전 독립 도로 일반화를 주장하지 않는다. SDK SaveSensorData ack가 timeout이어도4채널 파일 해시·타이밍 envelope로 검증하며, native exposure 동기화가 증명된 것으로 부르지 않는다.

## RGB 입력과 센서 품질

카메라의 JPEG quality 설정은90이지만, MORAI와OpenCV 인코더가 같거나 결과 픽셀이 일치한다는 뜻은 아니다. 오프라인 JPEG90 변환은 실제 ROS 입력의 **근사**다. 품질 적합/Dev/Cal은 canonical RGB를 한 번 변환해 X/y를 만들고, 온라인 수신 JPEG는 원본을 한 번 디코딩한다. 수신 JPEG를 다시 JPEG90으로 압축하지 않는다. 인지 학습과11/29 직접 비교는 canonical PNG였으며,11/30 단위의 새 주 확인은 GP 적합과 같은 JPEG90 근사·rawPNG 보조 평가를 구분한다.

최종 확인 중 전방 RGB texture가 검게 저장되는 센서 오류를 RGB 중복/신호 검사로 발견했다. **17조건 전체를 GT/예측 개봉 전에 무효화**하고 원본·기존 완료 표식을 보존했다. 같은26R1H3·카메라 설정·링크/조건을 복구한 뒤 동일 조건을 재수집했다. 모델·임계·gate는 유지했다. 장시간 SaveSensorData/render 자원 문제를 관측했지만 GPU 세대가 원인이라는 증거는 없다. native ROS 수신과 GT capture 모드는 따로 점검한다.

온라인 clip은 원본 JPEG·capture ID·선별 이유·모델 신원·환경 추정과 함께 저장한다. export는 GT-pending RGB index이며 자동 정답/학습 편입이 아니다. 동일 픽셀이 다른 시점에 관측된 경우 capture ID를 보존하고 중복 content group으로만 표시한다. 겹치는 clip의 동일 capture만 합친다.

[기본 추출기](../../../scripts/experiments/roi9_gp_20261125/extract.py) · [원본 등록기](../../../scripts/experiments/scene_cycle_20261128/register_cohort.py) · [최종 실행 도구](../../../scripts/experiments/final_cycle_20261129/README.md)

## 이전 기록

이전 설명·숫자·명령은 [11월29일 정리 전 가이드](../guides_20261129_before_final/README.md)에 원본/보존 해시와 함께 남겼다. 과거 수치는 현재 모집단에 재사용하지 않는다.

<a id="gt-없는-선별-후-정답-연결"></a>
