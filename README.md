# LSTM과 공간 상호작용을 이용한 차량 주행궤적 예측

교통물류데이터과학 및 인공지능 PBL · 5조 정채환·진하영·최형빈·전재현

과제①의 기본 LSTM 8조건과 과제②의 Convolutional Social Pooling LSTM 12조건을 비교한 분석이다. 노트북의 실제 표·그림과 과제② 원본 결과 CSV를 근거로 보고서를 작성했다. 공개 자료만으로 모델 재학습을 수행하는 저장소가 아니라, 완료 결과와 보고서 빌드를 재현하는 저장소다.

## 보고서

- [상세 통합 보고서 PDF](reports/integrated_report.pdf) · [Word](reports/integrated_report.docx) · [본문](reports/integrated_report.md)
- [교수님용 핵심 보고서 PDF](reports/professor_brief.pdf) · [Word](reports/professor_brief.docx)
- [과제① 기존 상세 보고서](reports/midterm_analysis_report.pdf)

## 주요 결과

과제①은 같은 시간 조건에서128유닛의 정규화 RMSE가 낮았고, 긴 과거의 효과는 일관되지 않았다. 선택한 LSTM의 Ego 원래 좌표 성분 RMSE는 일정속도보다3초24.72%,5초29.26% 낮았다. 학습·시험의 차량·프레임 중첩이 있어 독립 장면 성능으로 주장하지 않는다.

과제②는 검증 기반1차12건·2차18건 탐색 후 공통 paper 구조·학습률0.002·배치64·dropout0을 선택했다. 최종12조건 중 일정속도보다 기본 RMSE가 낮은 것은1조건뿐이었다. 미래5초에서 오차가 증가했고, 과거3→5초의 효과는 데이터별로 달랐다. 불리한 결과도 포함해 실제 활용의 한계를 설명한다.

과제①·②는 자료·출력 대상·정규화·평가 정의가 다르므로 점수의 직접 향상률로 비교하지 않는다.

## 분석 자료

- [과제① 노트북](notebooks/01_lstm_trajectory_analysis.ipynb)
- [과제② 완료 노트북과 한국어 주석](notebooks/02_csp_lstm_trajectory_analysis.ipynb)
- [과제② 공통 함수와 모델 소스](src/csp_lstm.py)
- [과제① 결과표](results/model_comparison.csv)
- [과제② 원본 시험 CSV](results/pbl2_original/test_results.csv)
- [과제② 선택 설정](results/pbl2_original/final_protocol.json)
- [실행과 보관 안내](docs/final_reproduction.md)
- [과제 요구사항 대조](docs/requirements_check.md)

## 보고서 자동 빌드

```bash
python -m pip install -r requirements-report.txt
python scripts/verify_report.py
python scripts/build_report.py
```

Word와 Markdown 보고서를 생성한다. GitHub Actions는 동일 명령 후 LibreOffice로 두 보고서를 PDF로 변환하고 결과물을 artifact로 보관한다. 모델 학습이나 시험 재평가는 실행하지 않는다. 공개 보고서의 수치·그림과 근거 파일이 일치하는지도 검사한다.

Windows 로컬은 Word에서 PDF로 내보낼 수 있다. Linux의 PDF 변환에는 LibreOffice와 한국어 글꼴이 필요하며 상세한 명령은 workflow에 있다.

## 원본 보관

원본 교통 데이터·학습 가중치·전처리 배열·재개 파일은 Drive와 로컬 전체 실행 ZIP에 별도 보관한다. 과제②는5조 US-101 0805–0820, I-80 0500–0515, 공통 CitySim을 사용했다.0750–0805 원본txt는 실습용으로 최종 과제② 입력을 대체하지 않는다.

## 방법과 출처

수업의 기본 LSTM 및 Deo·Trivedi의 CSP-LSTM 구조를 기준으로 했다. CitySim 진입·진출 매핑은 원본의 시간 방향으로 점검해 수정했다. Random Search와 단계적 예산 분리의 개념을 참고했지만 Hyperband 구현은 아니다. 예측모형 연구5편 비교와 참고문헌은 통합 보고서에 수록했다.

수치 설정별 값·출처·선택 이유·한계 60개 항목은 [설정 근거표](results/numerical_settings_rationale.csv)와 상세 보고서 부록 C에 정리했다. 문헌 기준값, 자체 계산 예산, 검증 선택값을 구분하며 전수 탐색이나 전역 최적성을 주장하지 않는다.

## 결과 해석과 인사이트

과제①의 35개, 과제②의 26개 코드 셀 바로 뒤에 결과 해석·인사이트·해석 범위를 배치했다. 함수 정의와 환경 설정에는 성능 결과를 만들어 넣지 않고 해당 단계의 의미와 한계를 설명했다. 노트북 끝에는 각각 최종 종합 해석을 추가했다. 상세 보고서는 8조건·12조건 각각의 해석표와 EDA·라벨 점검·학습곡선·기준 비교·실패 사례별 해석 및 최종 인사이트를 포함한다.

이번 변경은 코드 실행문·기존 출력·모델·성능 수치를 보존한 설명 보강이다. [보존 확인 기록](results/interpretation_integrity.json)에 코드 셀 전체의 해시를 저장하고 자동 검사한다. 과제① 부트스트랩에는 실행 출력과 실행 설명이 일치하지 않아 양의 신뢰구간이라는 기존 문장을 미확인 상태로 정정했다. 해당 구간은 실험 결과나 통계적 우월성 근거로 사용하지 않는다.

