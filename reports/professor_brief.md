# 차량 주행궤적 예측 핵심 분석 보고서

교통물류데이터과학 및 인공지능 5조 | 정채환·전재현·진하영·최형빈

## 1 연구 목적과 비교 설계

과거 궤적으로 미래 위치를 예측하고, 용량·관측 길이·예측 길이와 도로별 자료 차이를 비교했다. 

과제①은 기본 LSTM, 과제②는 이웃 차량의 공간 관계와 행동별 확률분포를 학습하는 CSP-LSTM이다. 

목적은 예측 오차가 정체 차량의 간격·차로 변경 상충·회전교차로 도착시간 분석에 주는 의미와 적용 전 추가 검증을 도출하는 것이다.

**표 1 수행 범위와 통제 조건**

| 항목 | 과제① | 과제② |
| --- | --- | --- |
| 자료 | 전처리 US-101 10000시나리오 | 배정 US-101·I-80·CitySim 각200대 |
| 비교 요인 | 유닛64/128 × 과거1/2초 × 미래3/5초 | 과거3/5초 × 미래3/5초 × 자료3개 |
| 분할 | 시나리오6800/1200/2000 | 자료별 Ego 140/20/40대 |
| 평가 | 7대 좌표성분 MAE·RMSE 및 추가 Ego | Ego MAE·RMSE(m), 혼합NLL |
| 완료 | 필수8조건·추가오차·기준·중첩분석 | 실험30번 + 최종모델 12개 평가 |

## 2 과제① 핵심 결과

과제①은 과제 예시와 계산 예산을 기준으로64·128의 두 용량을 비교했다. 

7초 자료에서 미래5초를 확보하도록 과거1·2초를 선택했다. 

다른 유닛·시간값을 전수 탐색한 것은 아니다. 

같은 시간 조건에서128유닛의 정규화 RMSE가 낮았지만 긴 과거의 이점은 일관되지 않았다. 

검증 선택 모델의 시험 MAE/RMSE는3초0.1544/0.2608,5초0.1813/0.2923이다.

동일 사례의 Ego 원래 좌표 성분 RMSE는 일정속도 대비 3초 1.8712→1.4088(24.72%), 5초 

3.7144→2.6274(29.26%)로 낮아졌다. 

차로 변화 집단은 8조건 모두 오차가 컸고 정지 상황의 종방향 과대예측도 관찰했다. 

다만 시험 시나리오의 94.30%에는 학습에도 등장한 Ego가 있어 독립 장면 일반화 성능으로 주장하지 

않는다.

## 3 과제② 데이터 점검과 선택

5조 US-101 0805–0820, I-80 0500–0515와 공통 RoundaboutA-01을 사용했다.  [6]

최소 과거6초·미래5초와 1초 간격의 공통 시작점을 확보했다. 

차량 선정 seed42, 분할 seed43이다. 

초기 CitySim 라벨이 2058/0/1로 편중돼 실제 이동 방향을 점검했고, 진입·진출 매핑 수정 후 555/28/1476으로 변경됐다. 

라벨2의 희소성은 남는다.

과제②는 동작이 확인된 원저자·실습 구조를 기준점으로 삼았다.  상대좌표·시간 구간·주변 격자와 행동 라벨을 구성했다. 속도·가속도 추가 입력 비교와 VIF 검정은 수행하지 않았다.

학습률은 Adam 0.001의 약 1/3~3배, 배치는 실습32~원저자128 사이64, dropout은0·0.3과 보조0.1로 범위를 정했다. 

54조합 전수 학습 대신 기준2＋무작위2를 비교하고 학습률3개를 두 seed로 재비교했다. 

예산에 따른 제한 탐색이며 최적성 보장은 아니다. 

R03(lr0.002·배치64·dropout0)을12조건에 적용했다.

## 4 과제② 시험 결과와 도로별 해석

12조건의 MAE·RMSE·NLL 시험 평가와 실제·예측 그림을 완료했다. 시험 차량은 자료별40대, 사례는 US-101 2113개·I-80 2783개·CitySim 389개다. 고속도로와 회전교차로의 두 범주로 제시하되 US-101·I-80은 각각 학습했으며 통합 고속도로 모델 하나를 학습한 것은 아니다.

**표 2 검증으로 선택한 모델의 시험 기본 RMSE 비교**

| 자료 | 미래3초 CSP / CV | 미래5초 CSP / CV |
| --- | --- | --- |
| US-101 | 1.8116 / 1.5308m | 5.0325 / 3.0579m |
| I-80 | 1.6243 / 1.5597m | 3.5707 / 3.0060m |
| CitySim | 4.8051 / 3.4665m | 11.0515 / 7.6042m |

선택은 각 자료·미래 길이에서 검증 NLL로 수행했다. 시험 RMSE가 가장 작은 조건을 다시 고른 표가 아니다. 전체 12조건 중 CSP-LSTM의 RMSE가 일정속도보다 낮은 것은 I80_H3_F3 한 조건(1.5043 대 1.5597m)뿐이었다.

결과의 교통적 의미: 미래3→5초에서 대응6쌍 모두 세 지표가 높아져 장기 도착시간·상충 분석에 같은 정확도를 기대할 수 없다. I-80은 NLL 개선과 MAP 위치 RMSE 악화가 함께 나타나, 분포 적합성만으로 위험한 경로를 놓치지 않는다고 판단할 수 없다. 해당 업무별 지표와 연결한 후속 검증이 필요하다.

## 5 결론과 교통 분야 활용

정체·차량추종에 적용: 정지 집단의 마지막 실제 이동은0인데 예측 편향은 +1.7370/+4.4850(3초/5초, 원래 좌표 단위)이었다. 정지한 선행차의 예측 위치로 간격을 계산하면 가용 공간을 크게 볼 수 있다. 따라서 정지·재출발 구간의 차간거리·정지 유지시간·출발 시점 재현성을 별도로 확인하는 검증자료로 활용한다.[12] 실제 대기행렬·용량 변화는 아직 계산하지 않았다.

합류·차로 변경 안전분석에 적용: 변화 사례는4.3%(86/2000개)였지만8조건 모두 오차가 높았다. SSAM은 차량 쌍의 궤적으로TTC·PET와 상충 유형을 분석한다.[10] 따라서 차로 변경 전후 실제·예측 궤적의 상충 판정·누락을 별도로 비교할 근거가 된다. 86개를 위험사건으로 해석하지 않으며 변경 시점·차체·주변 차량 궤적을 추가 구성해야 한다.

회전교차로 운영분석에 적용: 진입 용량은 순환 차량 사이 간격과 진입 행태에 연결된다.[11] CitySim은 긴 관측으로RMSE가6.96%·10.67% 낮아져 이력 활용의 가능성을 보였으나H5/F5는11.0515m였다. 진입 허용 판단에 바로 쓰기보다 상충지점 도착시간·수용/거절 간격을 재현하는지 추가 평가할 대상이다. 임계간격·용량·지체를 추정한 결과는 아니다.

예측기 선정에 적용: 미래3→5초의 대응6쌍 모두 오차가 커졌고, 일정속도 대비RMSE 개선은1/12조건, 차이는0.0554m뿐이었다. 시뮬레이션 예측기 채택 전 단순 기준과 시간별 위치·도착시간·상충 판정 및 처리시간을 비교해야 한다. 관측 궤적을 기준으로 미시 주행행태를 검증하는 접근과 연결된다.[9] 사고 감소·실시간 제어의 효과는 검증하지 않았다.

## 6 관련 연구와 근거

예측모형 연구[1–5]를 비교하고 CitySim 데이터의 근거[6]를 확인했다. 

제한 예산의 무작위 후보는[7], 단계별 학습 예산은[8]의 개념을 참고했다. 

Hyperband 자체를 구현하거나 문헌이 개별 수치의 최적성을 보장한 것은 아니다.

[1] Deo, N., & Trivedi, M. M. (2018). Multi-Modal Trajectory Prediction of Surrounding Vehicles with Maneuver based LSTMs. IEEE IV. arXiv:1805.05499.

[2] Deo, N., & Trivedi, M. M. (2018). Convolutional Social Pooling for Vehicle Trajectory Prediction. CVPR Workshops. arXiv:1805.06771.

[3] Hasan, M., et al. (2021). Maneuver-Aware Pooling for Vehicle Trajectory Prediction. arXiv:2104.14079.

[4] Hasan, M., et al. (2021). Maneuver-based Anchor Trajectory Hypotheses at Roundabouts. arXiv:2104.11180.

[5] Chandra, R., et al. (2019). TraPHic: Trajectory Prediction in Dense and Heterogeneous Traffic Using Weighted Interactions. CVPR. arXiv:1812.04767.

[6] Zheng, O., et al. (2024; online 2023). CitySim: A Drone-Based Vehicle Trajectory Dataset for Safety-Oriented Research and Digital Twins. Transportation Research Record. doi:10.1177/03611981231185768.

[7] Bergstra, J., & Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. JMLR, 13(10), 281–305.

[8] Li, L., et al. (2018). Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization. JMLR, 18(185), 1–52.

[9] FHWA (2021). Trajectory Investigation for Enhanced Calibration of Microsimulation Models. FHWA-HRT-21-071, pp. 35–36.

[10] FHWA (2008). Surrogate Safety Assessment Model (SSAM): Software User Manual. FHWA-HRT-08-050.

[11] Transportation Research Board (2010). Roundabouts: An Informational Guide, Second Edition. NCHRP Report 672, Chapter 4.

[12] FHWA (2020). Calibration in Quantitative Alternatives Analysis. FHWA-HOP-20-057, Chapter 3.
