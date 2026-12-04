"""Validate committed evidence and report inputs without importing ML frameworks."""
from pathlib import Path
import ast,csv,json,math,hashlib,re
R=Path(__file__).resolve().parents[1]
def rows(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
baseline=rows(R/'results/pbl2_original/test_results.csv')
final=rows(R/'results/pbl2_E55/results/test_results.csv')
assert len(final)==12 and len({r['experiment'] for r in final})==12
assert {(r['dataset'],int(r['history_seconds']),int(r['future_seconds'])) for r in final}=={(d,h,f) for d in ['US101','I80','CitySim'] for h in [3,5] for f in [3,5]}
assert all(int(r['test_vehicles'])==40 for r in final)
for r in final:
 for k in ['MAE_m_course','RMSE_m_course','NLL_feet','CV_RMSE_m_course']:assert math.isfinite(float(r[k]))
assert sum(float(r['RMSE_m_course'])<float(r['CV_RMSE_m_course']) for r in final)==1
supplement=R/'results/pbl2_E55'
extension=json.loads((supplement/'extension_plan.json').read_text(encoding='utf-8'))
assert extension['training']['pretrain_epochs']==5 and extension['training']['main_epochs']==50
assert hashlib.sha256(json.dumps({k:v for k,v in extension.items() if k!='fingerprint'},sort_keys=True,default=str).encode()).hexdigest()==extension['fingerprint']
decisions=json.loads((supplement/'decisions/selection_locked.json').read_text(encoding='utf-8'))
assert decisions['plan_fingerprint']==extension['fingerprint']
assert [x['experiments'] for x in decisions['families']]==[['US101_H3_F5','I80_H3_F5'],['CitySim_H5_F3']]
old_by_exp={r['experiment']:r for r in baseline}
for r in final:
 exp=r['experiment'];history=rows(supplement/'experiments'/exp/'history.csv')
 assert [int(x['epoch']) for x in history]==list(range(1,56))
 assert sum(x['phase']=='pretrain' for x in history)==5
 original_history=rows(R/'results/pbl2_original/histories'/(exp+'.csv'))
 for x,y in zip(original_history,history[:25]):
  assert x['phase']==y['phase'] and int(x['epoch'])==int(y['epoch'])
  for k in ['train_loss','val_loss','seconds']:assert math.isclose(float(x[k]),float(y[k]),rel_tol=1e-12)
 per=rows(supplement/'experiments'/exp/'test_metrics_by_time.csv')
 assert len({int(x['count']) for x in per})==1
 assert int(per[0]['count'])==int(r['test_anchors'])
 for target,col in [('MAE_m_course','mae_m'),('RMSE_m_course','rmse_m'),('NLL_feet','nll_feet'),('CV_RMSE_m_course','cv_rmse_m')]:
  assert math.isclose(float(r[target]),sum(float(x[col]) for x in per)/len(per),rel_tol=1e-12)
  before=float(old_by_exp[exp][target]);after=float(r[target])
  if r['dataset']!='CitySim':assert math.isclose(before,after,rel_tol=1e-12)
  elif target!='CV_RMSE_m_course':assert after<before
common=rows(supplement/'results/same_time_future_comparison.csv')
assert len(common)==18
assert all(float(x['F5-F3_rmse_m'])<0 for x in common if x['자료']!='CitySim')
assert all(float(x['F5-F3_rmse_m'])>0 for x in common if x['자료']=='CitySim')
selection=json.loads((R/'results/pbl2_original/final_protocol.json').read_text(encoding='utf-8'))
assert selection['winner']['recipe_id']=='R03'
assert selection['winner']['learning_rate']==.002 and selection['winner']['batch_size']==64
assert selection['winner']['architecture']['encoder_size']==64
for name in ['screen_results.csv','refine_results.csv']:
 data=rows(R/'results/pbl2_original'/name);assert len(data)==(12 if name.startswith('screen') else 18)
 assert all(r['status']=='ok' for r in data)
for path in (R/'notebooks').glob('*.ipynb'):
 nb=json.loads(path.read_text(encoding='utf-8'));assert nb['cells']
 for c in nb['cells']:
  if c['cell_type']=='code':
   source=''.join(c['source'])
   if not any(s.lstrip().startswith(('%','!')) for s in source.splitlines()):ast.parse(source)
  assert not any(o.get('output_type')=='error' for o in c.get('outputs',[])),path
for path in (R/'src').glob('*.py'):ast.parse(path.read_text(encoding='utf-8-sig'))
for name in ['report_blocks.json','summary_report_blocks.json']:
 blocks=json.loads((R/'report_source'/name).read_text(encoding='utf-8'))
 for b in blocks:
  if b['type']=='figure':assert (R/b['path']).is_file(),b['path']
  if b['type']=='table':assert all(len(row)==len(b['headers']) for row in b['rows'])
# 보고서12행과원본CSV의표시자릿수가일치하는지검사한다.
blocks=json.loads((R/'report_source/report_blocks.json').read_text(encoding='utf-8'))
table=next(b for b in blocks if b.get('title')=='과제② 필수 12조건 최종 시험 결과')
expected={(r['dataset'],int(r['history_seconds']),int(r['future_seconds'])):r for r in final}
for row in table['rows']:
 r=expected[(row[0],int(row[1]),int(row[2]))]
 for j,k in enumerate(['MAE_m_course','RMSE_m_course','NLL_feet','CV_RMSE_m_course'],3):assert abs(float(row[j])-float(r[k]))<=.000051
integrity=json.loads((R/'results/interpretation_integrity.json').read_text(encoding='utf-8'))
author_manifest=R/'report_source/final_author_manifest.json'
if author_manifest.exists():
 authority=json.loads(author_manifest.read_text(encoding='utf-8'))
 assert hashlib.sha256((R/authority['authority']).read_bytes()).hexdigest()==authority['sha256']
 assert (R/'reports/integrated_report.docx').read_bytes()==(R/authority['authority']).read_bytes(), 'Final author DOCX was overwritten'
 if 'pdf_sha256' in authority:
  assert hashlib.sha256((R/'reports/integrated_report.pdf').read_bytes()).hexdigest()==authority['pdf_sha256'], 'Reviewed Word PDF changed'
for record in integrity['notebooks']:
 nb=json.loads((R/'notebooks'/record['notebook']).read_text(encoding='utf-8'))
 code=[c for c in nb['cells'] if c['cell_type']=='code']
 digest=hashlib.sha256(json.dumps(code,ensure_ascii=False,sort_keys=True).encode('utf-8')).hexdigest()
 assert digest==record['code_and_output_sha256'], 'Executable code or retained outputs changed'
 assert len(code)==record['code_cells']
 annotations=[c for c in nb['cells'] if c.get('metadata',{}).get('interpretation')]
 assert len(annotations)==record['interpretation_cells']
 assert sorted(c['metadata']['original_cell_index'] for c in annotations)==record['interpreted_original_code_indices']
 assert any(c.get('metadata',{}).get('final_interpretation') for c in nb['cells'])
brief_manifest=R/'report_source/final_summary_manifest.json'
if brief_manifest.exists():
 authority=json.loads(brief_manifest.read_text(encoding='utf-8'))
 assert hashlib.sha256((R/authority['authority']).read_bytes()).hexdigest()==authority['sha256']
 assert (R/'reports/summary_report.docx').read_bytes()==(R/authority['authority']).read_bytes()
 if 'pdf_sha256' in authority:
  assert hashlib.sha256((R/'reports/summary_report.pdf').read_bytes()).hexdigest()==authority['pdf_sha256']
 brief=json.loads((R/'report_source/summary_report_blocks.json').read_text(encoding='utf-8'))
 refs=[b for b in brief if re.match(r'^\[\d+\] ',b.get('text',''))]
 assert len(refs)==authority['references'] and len(refs)>=8
print('PASS: notebook code/output preservation, selected interpretations, 12 final results, 30 successful trials, settings, figures and report data')

# 사용자 최종 파일과 배포 파일의 바이트 동일성 검사
for item in json.loads((R/"results/final_files.json").read_text(encoding="utf-8"))["files"]:
 data=(R/item["path"]).read_bytes()
 if item.get('sha256_normalization')=='LF line endings':data=data.replace(b'\r\n',b'\n')
 assert hashlib.sha256(data).hexdigest()==item["sha256"], item["path"]
print("PASS: final code and report files match final source hashes")

# 통합본의 최종 학습 예산과 실제 55에폭 출력 보존을 검사한다.
unified=json.loads((R/'notebooks/04_csp_lstm_final_integrated.ipynb').read_text(encoding='utf-8'))
original55=json.loads((R/'notebooks/03_csp_lstm_55epoch_supplement.ipynb').read_text(encoding='utf-8'))
assert unified['metadata']['final_integrated']['final_main_epochs']==50
assert unified['metadata']['final_integrated']['final_pretrain_epochs']==5
for cell in unified['cells']:
 origin=cell.get('metadata',{}).get('integrated_origin',{})
 if origin.get('notebook')=='03_csp_lstm_55epoch_supplement.ipynb' and cell['cell_type']=='code':
  assert cell.get('outputs',[])==original55['cells'][origin['cell_index']].get('outputs',[])
 if origin.get('notebook')=='02_csp_lstm_trajectory_analysis.ipynb' and origin.get('cell_index')==6:
  tree=ast.parse(''.join(cell['source']))
  budget=next(ast.literal_eval(x.value) for x in ast.walk(tree) if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FINAL_BUDGET' for t in x.targets))
  assert budget=={'pretrain_epochs':5,'main_epochs':50}
print('PASS: integrated final notebook budget and retained actual outputs')

# 실제 완료 피드백 실험: 기존 기준보고서를 자동 변경하지 않는다.
feedback=json.loads((R/'notebooks/05_lstm_professor_feedback.ipynb').read_text(encoding='utf-8'))
assert any(c.get('outputs') for c in feedback['cells'] if c['cell_type']=='code')
source='\n'.join(''.join(c['source']) for c in feedback['cells'] if c['cell_type']=='code')
assert any(isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='STAGE' for t in node.targets) and isinstance(node.value,ast.Constant) and node.value.value=='report' for node in ast.walk(ast.parse(source)))
assert 'l.LSTM(128)' in source
assert 'test_opened.json' in source
assert 'for history in [1,2,3,4]' in source
assert 'for history in [1,2,3,4,5,6]' in source
print('PASS: completed professor feedback experiment and preserved saved outputs')

fb=R/'results/pbl1_feedback128'
ft=rows(fb/'final_test_results.csv')
assert len(ft)==8
assert sum(float(x['ego_component_rmse'])<float(x['cv_ego_component_rmse']) for x in ft)==0
assert len(rows(fb/'history_validation.csv'))==4
assert len(rows(fb/'budget/budget_comparison.csv'))==9
assert json.loads((fb/'selected_budget.json').read_text(encoding='utf-8'))['max_epochs']==300
for done in (fb/'jobs').glob('*/complete.json'):
 info=json.loads(done.read_text(encoding='utf-8'));log=rows(done.parent/'training_log.csv')
 best=min(range(len(log)),key=lambda i:float(log[i]['val_loss']))
 assert len(log)==info['completed_epochs'] and best+1==info['best_epoch']
 assert math.isclose(float(log[best]['val_loss']),info['val_mse'],rel_tol=1e-12)
print('PASS: feedback8 test conditions,4 history conditions and original learning logs')

# 실제추가학습용팀공동노트북06은기존완료결과와구분해미실행상태로보존한다.
joint=json.loads((R/'notebooks/06_csp_lstm_team_joint_experiments.ipynb').read_text(encoding='utf-8'))
assert all(not c.get('outputs') for c in joint['cells'] if c['cell_type']=='code')
joint_source='\n'.join(''.join(c['source']) for c in joint['cells'] if c['cell_type']=='code')
assert "STAGE='plan'" in joint_source
assert "'main_epochs':50" in joint_source
assert "'regularization_dropouts':[0.,.1,.3]" in joint_source
assert "'regularization_seeds':[42,123]" in joint_source
assert 'class TeamSocialPoolingLSTM' in joint_source
assert "variant=='no_social'" in joint_source or "variant=='full'" in joint_source
assert 'select_map(modes,lp,lop)' in joint_source
assert 'same_time_history.csv' in joint_source
print('PASS: joint experiment notebook separates new dropout and matched social ablation from old results')
