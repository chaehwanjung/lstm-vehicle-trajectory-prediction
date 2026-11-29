# 과제①·② 전체 자료 보관과 실행

[전체 자료 다운로드](https://github.com/chaehwanjung/lstm-vehicle-trajectory-prediction/releases/tag/team5-evidence-20261129)

| 파일 | 내용 |
| --- | --- |
| PBL1_Team5_source_data.zip | 과제① US101 전처리 시나리오 10,000개 원본 pickle |
| PBL2_Team5_source_data.zip | 5조 US-101 0805–0820, I-80 0500–0515, RoundaboutA-01 원본 |
| PBL2_Team5_full_results.zip | 내려받은 과제② 전체 실행 결과: 전처리, 차량 분할, 탐색, 12조건 모델, CSV, PNG, 체크포인트 |

대용량 파일은 Git 이력 대신 Releases에 보관한다. 원본 자료 4개와 ZIP 3개의 크기 및 SHA-256은 `data/archive_manifest.json`에 기록한다. 과제② ZIP의 전체 내부 경로는 `data/pbl2_results_archive_index.json`으로 확인한다. 다른 조 배정 파일과 실습용 0750–0805 txt는 과제②의 실제 입력으로 묶지 않는다.

과제① 노트북·출력·결과표·그림·보고서는 저장소에 있다. 과제①의 기존 학습 가중치·scaler·분할 파일은 현재 로컬에서 확인하지 못했으므로 모든 실행 파일을 확보했다고 표현하지 않는다. 과제①의 기존 Drive 실행 폴더가 있다면 계속 보관해야 한다.

원본 데이터는 출처와 수업의 이용 범위를 따른다. 외부 논문과 수업 강의자료는 보고서의 출처를 통해 확인하며, 참고 논문 PDF를 임의로 복제해 포함하지 않는다.

## 결과 확인과 보고서 빌드

1. 저장된 분석 결과는 `notebooks`와 `results`, 원본 그림은 `assets`, 보고서는 `reports`에서 확인한다.
2. 보고서 생성은 README의 빌드 명령을 사용한다. GitHub Actions가 검사 및 문서 생성을 자동 수행한다.
3. 결과 확인만 할 때는 노트북의 전체 실행이나 모델 학습을 시작하지 않는다.
4. 과제②를 다시 실행하려면 원본 ZIP의 `PBL2_data`를 Drive의 MyDrive 아래에 놓고, 전체 실행 결과를 별도의 결과 폴더에 복원한 뒤 설정 경로를 맞춘다. 기존 시험 결과를 보고 다시 튜닝하지 않는다.
5. `*.pkl`, `*.pickle`, PyTorch 체크포인트는 신뢰하는 본 프로젝트 파일만 연다.

## 최신55에폭 공유 결과

[55에폭 보완 ZIP 다운로드](https://github.com/chaehwanjung/lstm-vehicle-trajectory-prediction/releases/tag/team5-e55-supplement-20261130)

PBL2_Team5_E55_feedback.zip은12조건55에폭이력·검증/시험지표·선정·그림을포함한다. 기존전체실행ZIP은25에폭보관본이며둘을혼동하지않는다.55에폭best/last가중치와개별예측배열은Drive의team5_v3_E55에계속보관해야한다.
