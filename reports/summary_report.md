# 차량 주행궤적 예측 요약 보고서

교통물류데이터과학 및 인공지능 5조 | 정채환·전재현·진하영·최형빈

## 1 연구 목적과 비교 설계

과거 차량 궤적으로 미래 위치를 예측하고, 모델 용량·관측 길이·예측 길이와 도로별 차이를 비교하였다. 과제①은 기본 LSTM, 과제②는 주변 차량의 공간 관계와 행동별 확률분포를 반영하는 CSP-LSTM이다. 복잡한 모델이 일정속도 기준보다 실제로 나은지 확인하였다.

**표 1 표 1분석 범위와 통제 조건**

| 항목 | 과제① 기본 LSTM | 과제② CSP-LSTM |
| --- | --- | --- |
| 자료 | US-101 전처리 시나리오 10,000개 | 배정 US-101·I-80·CitySim 각 200대 |
| 실험 요인 | 유닛 64·128 / 과거 1·2초 / 미래 3·5초 | 과거 3·5초 / 미래 3·5초 / 자료 3개 |
| 학습·검증·시험 | 시나리오 6,800 / 1,200 / 2,000개 | 자료별 Ego 차량 140 / 20 / 40대 |
| 비교 규모 | 필수 8조건과 상황별 추가 분석 | 설정 탐색 30건과 필수 12조건 |
| 평가 | 7대 좌표 성분 MAE·RMSE, 추가 Ego 분석 | Ego MAE·RMSE(m), 혼합분포 NLL |

## 2 과제① 핵심 결과

과제 예시와 계산 예산에 따라 유닛 64·128을 비교하고, 7초 자료에서 미래 5초를 확보하도록 과거 1·2초를 설정하였다. 같은 시간 조건에서는 128유닛의 정규화 RMSE가 낮았지만 긴 과거의 이점은 일관되지 않았다. 검증 선택 모델의 시험 MAE/RMSE는 미래 3초 0.1544/0.2608, 미래 5초 0.1813/0.2923이었다.

Ego 원래 좌표 성분 RMSE는 일정속도 대비 미래 3초 1.8712→1.4088(24.72%), 미래 5초 3.7144→2.6274(29.26%) 낮았다. 과제②의 거리 RMSE(m)와 직접 비교하지 않는다. 시험 시나리오의 94.30%에 학습에도 등장한 Ego가 있어 독립 장면 일반화 성능으로 주장할 수 없다.

## 3 과제② 데이터 점검과 설정 선택

5조 US-101 08:05–08:20, I-80 17:00–17:15와 공통 RoundaboutA-01을 사용하였다.[6] 최소 과거 6초·미래 5초를 확보하고 시작점을 1초 간격으로 선정했다. 차량 선정/분할 seed는 42/43이다. CitySim 진입·진출 매핑을 실제 이동 방향으로 수정해 라벨 수가 2,058/0/1→555/28/1,476으로 바뀌었으나 희소 행동은 남았다.

원저자·실습 구조에서 학습률 0.0003·0.001·0.003, 배치 32·64·128, dropout 0·0.1·0.3의 범위를 구성했다. 54조합 중 기준 2개와 무작위 2개를 선별한 뒤 학습률 3개를 두 seed로 비교하였다.[7,8] 선택한 R03(학습률 0.002·배치 64·dropout 0)을 12조건에 적용하고, 기존 사전 5＋본 20에서 사전 5＋본 50으로 연장했다. 전수 탐색이나 최적성 보장은 아니다.

## 4 과제② 시험 결과와 대표 설정

12조건 모두 검증 최저 모델로 평가했다. 시험 차량은 자료별 40대, 사례는 US-101 2,113·I-80 2,783·CitySim 389개다. 예측시간을 고속도로 5초·회전교차로 3초로 정한 뒤 관측 길이는 검증으로 선택했다. 고속도로 두 자료는 각각 학습하므로 두 대표 설정과 실제 가중치 3개를 구분한다.

**표 2 표 2검증으로 고정한 도로별 대표 모델의 시험 결과**

| 자료 | 과거→미래 | MAE(m) | RMSE(m) | CV RMSE(m) | NLL |
| --- | --- | --- | --- | --- | --- |
| US-101 | 3초→5초 | 3.9632 | 5.0325 | 3.0579 | 4.4390 |
| I-80 | 3초→5초 | 2.4949 | 3.5707 | 3.0060 | 4.1425 |
| CitySim | 5초→3초 | 3.9431 | 3.6922 | 3.4665 | 5.2590 |

CV는 최근 1초의 관측 변위로 계산한 일정속도 기준이다. MAE는 |dx|+|dy| 평균, RMSE는 시점별 거리 RMSE의 시간 평균이다. NLL은 feet 좌표의 확률밀도 기준이다.

고속도로 8조건은 기존 최선 모델이 유지됐고, CitySim 4조건은 검증 모델이 갱신되며 시험 세 지표가 모두 낮아졌다. CitySim H5/F3 RMSE는 4.8051→3.6922m(23.16% 감소)였다. 전체 12조건 중 일정속도보다 RMSE가 낮은 것은 I80_H3_F3 한 조건(1.5043 대 1.5597m)뿐이었다.

미래 3→5초의 대응 6쌍 모두 전체 평균 오차가 증가했다. 그러나 같은 1·2·3초에서 RMSE를 비교하면 고속도로는 5초 출력 모델이, CitySim은 3초 출력 모델이 더 낮았다. 전체 구간 평균과 가까운 미래의 정확도를 구분해야 한다.

## 5 교통 분야 핵심 인사이트

① 정체 차량은 정지 상태를 유지하는지 따로 평가해야 한다. 정지 차량을 앞으로 이동할 것으로 예측하면 앞차와의 공간을 크게 볼 수 있다. 정지 유지시간·재출발 시점의 재현성을 별도로 확인해야 한다.

② 합류부에서는 차로 변경 상황의 성능을 따로 확인해야 한다. 차로 변화 사례는 시험의 4.3%지만 8조건 모두 유지 사례보다 오차가 컸다. 전체 평균만으로 합류부에 적합한 모델이라고 판단하면 안 된다.

③ 관측 길이와 예측 길이는 도로와 활용 목적에 맞춰 판단해야 한다. CitySim의 과거 3→5초 확대는 미래 3·5초 RMSE를 17.79%·11.89% 낮췄다. 그러나 H5/F3의 평균 3.6922m와 3초 시점 10.5357m는 달라, 평균만으로 진입 가능 여부를 판단할 수 없다.

④ 복잡한 모델의 채택은 단순 기준 대비 이득으로 판단해야 한다. 일정속도 대비 RMSE 개선은 1/12조건, 차이는 0.0554m였다. 도입 전 위치 오차와 함께 도착시간·상충 판정·처리시간의 개선도 검증해야 한다.

## 6 적용 한계

기존 시험 결과를 본 뒤의 학습 연장이므로 새로운 독립 시험이 아니다. 최종 12조건은 단일 seed이며 탐색의 두 seed 반복과 다르다. 희소 행동과 공간 표현의 한계가 남아 있고, TTC·PET·충돌률·확률 보정·실시간성은 평가하지 않았다. 사고 감소나 안전제어 가능성을 입증한 결과가 아니다.

## 참고문헌

예측모형 연구 [1–5]는 시간 정보·주변 차량 상호작용·행동별 다중 경로를 다루는 연구 흐름을 비교하는 근거로 사용하였다. [6]은 데이터 설명, [7,8]은 제한 예산 탐색의 개념적 근거다. Hyperband 자체를 구현하거나 모든 설정의 최적성을 입증한 것은 아니다.

[1] Deo, N., & Trivedi, M. M. (2018). Multi-Modal Trajectory Prediction of Surrounding Vehicles with Maneuver based LSTMs. IEEE Intelligent Vehicles Symposium.
https://arxiv.org/abs/1805.05499

[2] Deo, N., & Trivedi, M. M. (2018). Convolutional Social Pooling for Vehicle Trajectory Prediction. CVPR Workshops.
https://arxiv.org/abs/1805.06771

[3] Hasan, M., et al. (2021). Maneuver-Aware Pooling for Vehicle Trajectory Prediction.
https://arxiv.org/abs/2104.14079

[4] Hasan, M., et al. (2021). Maneuver-based Anchor Trajectory Hypotheses at Roundabouts.
https://arxiv.org/abs/2104.11180

[5] Chandra, R., et al. (2019). TraPHic: Trajectory Prediction in Dense and Heterogeneous Traffic Using Weighted Interactions. CVPR.
https://arxiv.org/abs/1812.04767

[6] Zheng, O., et al. (2024; online 2023). CitySim: A Drone-Based Vehicle Trajectory Dataset for Safety-Oriented Research and Digital Twins. Transportation Research Record.
https://doi.org/10.1177/03611981231185768

[7] Bergstra, J., & Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. Journal of Machine Learning Research, 13, 281–305.
https://www.jmlr.org/papers/v13/bergstra12a.html

[8] Li, L., et al. (2018). Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization. Journal of Machine Learning Research, 18(185), 1–52.
https://www.jmlr.org/papers/v18/16-558.html
