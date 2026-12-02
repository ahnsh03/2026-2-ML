# 이미지 사용 가이드

| 용도 | 폴더 | 비교 NN | 예산·반복 |
|---|---|---|---|
| 희소 환경의 긍정 결과 예시 | [rare_case_contacts](rare_case_contacts/) / [개별 이미지](rare_cases/frame_index.json) | 원래 v6 / RareUniform / RareGPQuality | 추가 128장, 첫 쌍 rep0·seed20261205 |
| 넓은 풀의 전체 비교 예시 | [case_contacts](case_contacts/) / [개별 이미지](cases/frame_index.json) | 원래 v6 / UniformRandom / RGB-balanced GP | 추가 2,048장, 첫 쌍 rep0 |

두 묶음은 같은 사전 지정 12개 장면(첫 위치 × 6날씨 × 01/13시)을 사용한다. 새로운 24개 장면이 아니다. 각 묶음 96개 표시 layer이며 세 반복 평균은 아니다. 긍정 결과의 그래프는 [05](figures/05_rare_condition_stress.png), 전체 비교는 [01](figures/01_original_v6_budget_curves.png)과 연결한다. 128장 성과를 설명하면서 2,048장 자식 이미지를 대신 넣지 않는다.

개별 이미지는 640×360(16:9)이다. PPT에서도 종횡비를 고정하고 가로 또는 세로 한쪽 기준으로 맞춘다. contact는 RGB·실제 Semantic GT·각 NN 출력/오류를 함께 비교하므로 전체 판을 잘라 쓰기보다 개별 layer를 골라 같은 크기로 배치해도 된다. 모든 날씨의 낮/밤 사례를 보존했고 결과를 본 뒤 유리한 장면이나 seed를 고르지 않았다.

GT 클래스의 흰색·노란색은 차선, 빨간색은 별도 정지선이다. 차선 오류 표시의 초록=TP, 분홍=FP, 보라=FN이다. `GP`는 GP가 분할했다는 뜻이 아니라 GP가 고른 자료로 학습한 TwinLiteNet+ 출력이다. GT는 시뮬 Semantic 기준이며 사람의 가시범위 정답으로 해석하지 않는다.

`frame_index.json`에 입력 RGB/Semantic 해시, 모델 체크포인트 해시, 표시 파일 해시와 TP/FP/FN/IoU가 있다. 사례 그림의 수치는 공식 평가의 같은 FP32 batch에서 나온 집계와 정확히 대조했다. 원래 RGB의 alpha를 제외한 읽기 방식은 모델 평가와 동일하다.
