# LSTM과 공간 상호작용을 이용한 차량 주행궤적 예측

교통물류데이터과학 및 인공지능 PBL · 5조 정채환·진하영·최형빈·전재현

과제①의 기본 LSTM 8조건과 과제②의 Convolutional Social Pooling LSTM 12조건을 비교한 분석이다. 노트북의 실제 표·그림과 과제② 원본 결과 CSV를 근거로 보고서를 작성했다. 코드·저장 결과·보고서 빌드와 대용량 원본의 다운로드 경로를 함께 관리한다. 모델 학습과 보고서 빌드는 분리한다.

## 과제② 조원 아이디어 결합 추가 실험 코드

**새 실험을 수행할 파일은 [노트북06](notebooks/06_csp_lstm_team_joint_experiments.ipynb)이다.** 기존04의 결과 조회·점검과 구분한다.

- 공통 전처리·분할을 team5_v2에서 읽고 새 team5_joint_v1에 저장한다. 기존25/55에폭 결과는 덮어쓰지 않는다.
- 과적합 대응은50에폭미만재학습이아니라 사전5＋본50을유지한Dropout0/0.1/0.3의3자료×2seed검증비교18조건이다.
- 선정Dropout으로full12조건과주변관측만제거한12조건을같은구조·예산에서짝지어학습한다.선정trial3개를동일fingerprint확인후재사용하므로총42조건기록·중복제외39회새학습이다.
- 검증으로대표설정을고정한후시험평가한다.동일시점·진행방향·정지·차로변화·속도변화별오차,일정속도비교와학습곡선을생성한다.
- 기본plan은학습·Drive변경을하지않는다. audit→regularization→lock→train→validate→test→analyze→export순서이며실제학습에GPU가필요하다.
- **작은가상자료로모델·학습·평가·재개·전체분석을점검했지만실제교통데이터새학습은아직수행하지않았다. 성능개선을주장하지않으며보고서는변경하지않았다.**

[코드점검기록](results/pbl2_joint_code_checks.json) · [공동실험함수소스](src/csp_lstm_joint.py)

## 팀 코드 통합과 교수님 피드백 반영

- [과제① 교수님 피드백 추가 실험 코드](notebooks/05_lstm_professor_feedback.ipynb): 유닛128 고정, 미래3초에서 과거1~4초, 미래1초에서 과거1~6초, 에폭 상한50/100/300과patience5/10/30을 비교한다. 학습 예산·history·최종8조건 시험평가를 완료한 실제 출력 포함본이다. 기본report는 저장 결과를 읽는다. 선택long_history는 미실행이며 기존01과는 다른 추가실험이다.
- [과제② 팀 통합 코드](notebooks/04_csp_lstm_final_integrated.ipynb): 기존55에폭 코드·출력은 보존하고, 검증자료만 이용한 대표설정·유효예측점 가중평균·평가표본·행동라벨 지지도를 점검한다.
- [구성원별 코드 대조와 채택 기록](results/team_code_integration_audit.json) · [코드 점검 결과](results/team_code_checks.json)

교수님 피드백은 최형빈 보고서에 기록된 구두 전달 내용이다. 최형빈의 실제 NumPy 실험 원코드는 제공되지 않았으므로 결과 수치를 차용하지 않고 우리TensorFlow 구조로 새 실험을 구현했다. 동일 학습경로에서9가지 중단규칙을 재현하는 비교는 독립학습9회가 아니다. 과거7초와 양의 미래 구간은 현재7초 자료에서 동시에 확보할 수 없다.

**이번 업데이트는 코드만 변경했다. 기존 보고서와 실험 결과 수치는 수정하지 않았다. 과제① 피드백 실험의 원본CSV·로그와 실제 실행 노트북을 대조했다. 기존 보고서는 아직 갱신하지 않았다.**

## 최종 제출 파일

아래 코드와 보고서가 최종 수정본이다. 과제②의 최종 결과는 총 55에폭 실행 완료본을 따른다.

| 구분 | 최종 파일 |
|---|---|
| 과제① 기존 완료 분석 코드 | [실행 결과와 해석이 포함된 노트북](notebooks/01_lstm_trajectory_analysis.ipynb) |
| 과제② 팀 공동 추가실험 코드 | [Dropout·주변정보 유무·상황별 분석 실행 노트북06](notebooks/06_csp_lstm_team_joint_experiments.ipynb) |
| 과제② 기존55에폭 결과 보존 | [기존 완료 결과 확인 노트북04](notebooks/04_csp_lstm_final_integrated.ipynb) |
| 전체 연구보고서 | [Word](reports/integrated_report.docx) · [PDF](reports/integrated_report.pdf) |
| 사용자 수정 요약 보고서 | [Word](reports/summary_report.docx) · [PDF](reports/summary_report.pdf) |

최종 파일의 동일성은 [최종본 확인 기록](results/final_files.json)으로 검사한다. 노트북02와 `results/pbl2_original`은 전처리·탐색·기존 25에폭 실행의 이전 기록이며, 최신 시험 결과는 `results/pbl2_E55`다. 최종 통합 노트북 하나에 전처리·후보 탐색·새 55에폭 학습 경로와 기존 완료 결과 재사용 경로를 모두 포함했다. 다른 노트북 파일을 열거나 불러올 필요가 없다. 기본 review는 학습 없이 기존 결과만 표시하며, fresh는 새 폴더에서 처음부터 사전5＋본50으로 수행한다. 노트북02·03은 이전 실행 증거로만 보관한다.

## 보고서

- [상세 통합 보고서 PDF](reports/integrated_report.pdf) · [Word](reports/integrated_report.docx) · [본문](reports/integrated_report.md)
- [요약 보고서 PDF](reports/summary_report.pdf) · [Word](reports/summary_report.docx)
- [과제① 기존 상세 보고서](reports/midterm_analysis_report.pdf)

## 주요 결과

과제①은 같은 시간 조건에서128유닛의 정규화 RMSE가 낮았고, 긴 과거의 효과는 일관되지 않았다. 선택한 LSTM의 Ego 원래 좌표 성분 RMSE는 일정속도보다3초24.72%,5초29.26% 낮았다. 학습·시험의 차량·프레임 중첩이 있어 독립 장면 성능으로 주장하지 않는다.

과제②는 검증 기반1차12건·2차18건 탐색 후 공통 paper 구조·학습률0.002·배치64·dropout0을 선택했다. 최종12조건 중 일정속도보다 기본 RMSE가 낮은 것은1조건뿐이었다. 미래5초에서 오차가 증가했고, 과거3→5초의 효과는 데이터별로 달랐다. 불리한 결과도 포함해 실제 활용의 한계를 설명한다.

과제①·②는 자료·출력 대상·정규화·평가 정의가 다르므로 점수의 직접 향상률로 비교하지 않는다.

## 분석 자료

- [과제① 노트북](notebooks/01_lstm_trajectory_analysis.ipynb)
- [과제② 최종 통합 분석 코드](notebooks/04_csp_lstm_final_integrated.ipynb)
- [과제② 이전 25에폭 및 전처리·탐색 기록](notebooks/02_csp_lstm_trajectory_analysis.ipynb)
- [과제② 공통 함수와 모델 소스](src/csp_lstm.py)
- [과제① 결과표](results/model_comparison.csv)
- [과제② 최종 55에폭 시험 CSV](results/pbl2_E55/results/test_results.csv)
- [과제② 선택 설정](results/pbl2_original/final_protocol.json)
- [실행과 보관 안내](docs/final_reproduction.md)
- [과제 요구사항 대조](docs/requirements_check.md)

## 보고서 자동 빌드

```bash
python -m pip install -r requirements-report.txt
python scripts/verify_report.py
python scripts/build_report.py
```

Word와 Markdown 보고서를 생성한다. GitHub Actions는 동일 명령 후 LibreOffice로 두 보고서를 PDF로 변환하고 결과물을 artifact로 보관한다. 모델 학습이나 시험 재평가는 실행하지 않는다. 공개 보고서의 수치·그림과 근거 파일이 일치하는지,55에폭 로그의 첫25에폭이 원본과 같은지도 검사한다.

Windows 로컬은 Word에서 PDF로 내보낼 수 있다. Linux의 PDF 변환에는 LibreOffice와 한국어 글꼴이 필요하며 상세한 명령은 workflow에 있다.

## 원본 보관

원본 교통 데이터와 과제②의 학습 가중치·전처리 배열·재개 파일은 [GitHub Releases 전체 자료](https://github.com/chaehwanjung/lstm-vehicle-trajectory-prediction/releases/tag/team5-evidence-20261129)에서도 내려받을 수 있다. Drive와 로컬 ZIP도 함께 유지한다. 과제① 학습 가중치와 scaler는 현재 로컬에서 확인되지 않아 포함했다고 주장하지 않는다. 과제②는5조 US-101 0805–0820, I-80 0500–0515, 공통 CitySim을 사용했다.0750–0805 원본txt는 실습용으로 최종 과제② 입력을 대체하지 않는다.

## 방법과 출처

수업의 기본 LSTM 및 Deo·Trivedi의 CSP-LSTM 구조를 기준으로 했다. CitySim 진입·진출 매핑은 원본의 시간 방향으로 점검해 수정했다. Random Search와 단계적 예산 분리의 개념을 참고했지만 Hyperband 구현은 아니다. 예측모형 연구5편 비교와 참고문헌은 통합 보고서에 수록했다.

수치 설정별 값·출처·선택 이유·한계 63개 항목은 [설정 근거표](results/numerical_settings_rationale.csv)와 상세 보고서 부록 C에 정리했다. 문헌 기준값, 자체 계산 예산, 검증 선택값을 구분하며 전수 탐색이나 전역 최적성을 주장하지 않는다.

## 최종 보고서 기준본

사용자가 직접 최종 편집한 Word 파일을 [상세 DOCX 기준본](report_source/final_author_edited.docx)으로 보관한다. 상세 보고서의 내용·표·그림·서식은 이 파일을 따른다. [요약 보고서 DOCX 기준본](report_source/final_summary_edited.docx)은 사용자가 편집한 본문·표·페이지 배치를 보존하고 사용자가 수정한 핵심 인사이트 및 한계와 참고문헌 8편을 포함한 3페이지 문서다. 자동 빌드는 두 기준 DOCX를 그대로 복사하며 기존 생성 서식으로 덮어쓰지 않는다. JSON과 Markdown은 기준 DOCX의 내용 추출본이다. 과제①과 기존25에폭 노트북의 코드·출력을 보존하고, 과제② 최종 표·해석은55에폭 보완 결과로 갱신했다.

## 해석 범위

결과 비교·데이터 진단·실패 분석처럼 해석이 필요한 위치에만 설명을 남겼다. 환경 설정·경로·함수 정의의 불필요한 인사이트와 중복 설명은 제거했다. 기존 EDA·잔차·상황별 해석은 유지하고 노트북 끝에 최종 종합 해석을 배치했다. 보고서는 원래 결과표와 핵심 해석을 중심으로 정리하고 정지 편향·seed 변동·NLL과 RMSE 차이 및 최종 시사점만 보강했다.

이번 변경은 코드 실행문·기존 출력·모델·성능 수치를 보존한 설명 보강이다. [보존 확인 기록](results/interpretation_integrity.json)에 코드 셀 전체의 해시를 저장하고 자동 검사한다. 과제① 부트스트랩에는 실행 출력과 실행 설명이 일치하지 않아 양의 신뢰구간이라는 기존 문장을 미확인 상태로 정정했다. 해당 구간은 실험 결과나 통계적 우월성 근거로 사용하지 않는다.


최종 활용 해석은 FHWA의 차량추종·차로 변경 보정, SSAM의 상충지표, NCHRP의 회전교차로 간격 분석과 실제 실험 결과를 연결한다. 해당 지표의 후속 계산과 이미 확인한 결과를 구분한다.

연구 목적·입력 가공·영역별 결과 해석·최종 활용·참고문헌을 같은 범위로 맞췄다. 상대좌표·시간 구간·격자·과제① 표준화는 수행했으며 속도 추가 입력 비교·상관행렬/VIF·특성 제거 실험은 수행하지 않았다. 미수행 분석을 결과로 기재하지 않는다.

## 전체 자료 내려받기와 파일 점검

- [전체 자료 안내](docs/archive_downloads.md)
- [압축파일 크기·SHA-256 및 원본 4개 파일 목록](data/archive_manifest.json)
- [과제② 전체 실행 결과 내부 파일 목록](data/pbl2_results_archive_index.json)
- [저장소 전체 파일 점검 기록](results/repository_inventory.json)

보고서 수정은 저장된 실험 코드와 출력에 영향을 주지 않는다. 자동 빌드는 노트북 코드·출력 보존, 12조건 결과, 탐색 30건 및 문서 기준본을 검사한다.

## 최신 과제② 결과는55에폭 보완본

최종학습은 사전5＋본50＝총55에폭이다. 기존25에폭에서30을추가했으며, 구조·학습률·배치·분할·seed를유지했다. 고속도로8조건은기존best가유지됐고 CitySim4조건은갱신됐다. 기존시험자료를이미본뒤의사후보완이며새독립시험이아니다.

- [최종 통합 분석 코드](notebooks/04_csp_lstm_final_integrated.ipynb): Drive에서내려받은실제실행출력·학습곡선·평가표를포함한다. 시험표를공유ZIP과대조했으며코드·출력은보존했다.
- [최종12조건 시험표](results/pbl2_E55/results/test_results.csv) · [검증표](results/pbl2_E55/results/validation_results.csv)
- [동일1·2·3초 비교](results/pbl2_E55/results/same_time_future_comparison.csv) · [수렴점검](results/pbl2_E55/results/convergence_audit.csv)
- [대표설정 고정기록](results/pbl2_E55/decisions/selection_locked.json): 고속도로H3/F5, 회전교차로H5/F3. 실제가중치는US101·I80·CitySim별3개다.
- [공유ZIP 대조검사](results/pbl2_E55/verified_evidence.json) · [55에폭 결과자료 다운로드](https://github.com/chaehwanjung/lstm-vehicle-trajectory-prediction/releases/tag/team5-e55-supplement-20261130)

`results/pbl2_original`과 노트북02는기존25에폭기록을보존한다. 최신결과는`results/pbl2_E55`와상세·요약보고서를따른다.55에폭가중치·optimizer·개별예측배열은공유ZIP에없고 Drive/team5_v3_E55에보관한다.

동일시점RMSE는고속도로의12개비교에서F5출력모델이낮고 CitySim의6개비교에서는F3모델이낮았다. 전체구간평균의증가만으로가까운미래의정확도를단정하지않는다. 일정속도보다기본RMSE가낮은조건은여전히1/12이다.


최신 편집본: 전체 연구보고서 27쪽, 요약 보고서 3쪽(본문 2쪽·참고문헌 1쪽). 요약 보고서는 사용자 최종 수정본을 그대로 PDF로 변환했다.

## 과제① 교수님 피드백 실험 완료

[실제 완료 노트북05](notebooks/05_lstm_professor_feedback.ipynb) · [원본 시험표](results/pbl1_feedback128/final_test_results.csv) · [ZIP·노트북 대조기록](results/pbl1_feedback128/verified_evidence.json)

최대300·patience30을 검증으로 선택했다. 미래3초의 과거1~4초 비교에서2초가 가장 낮은 검증MSE였고, 최종8조건은dropout0.01이0.2보다 대응4쌍 모두 낮은 시험오차였다. Ego 구간성분RMSE는8조건 모두 일정속도보다 높아 단순기준 대비 이득을 확보하지 못했다. 좌표 원단위는m로단정하지 않는다. long_history는 미실행이다. **보고서는 사용자의 보류 지시에 따라 그대로 유지했다.**

[과제① 피드백 실행 ZIP 전체 다운로드](https://github.com/chaehwanjung/lstm-vehicle-trajectory-prediction/releases/download/team5-pbl1-feedback-20261204/PBL1_Team5_feedback128_results.zip) · [파일 크기·해시·보관내용](data/pbl1_feedback_archive.json)
