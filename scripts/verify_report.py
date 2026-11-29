"""Validate committed evidence and report inputs without importing ML frameworks."""
from pathlib import Path
import ast,csv,json,math,hashlib
R=Path(__file__).resolve().parents[1]
def rows(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
final=rows(R/'results/pbl2_original/test_results.csv')
assert len(final)==12 and len({r['experiment'] for r in final})==12
assert {(r['dataset'],int(r['history_seconds']),int(r['future_seconds'])) for r in final}=={(d,h,f) for d in ['US101','I80','CitySim'] for h in [3,5] for f in [3,5]}
assert all(int(r['test_vehicles'])==40 for r in final)
for r in final:
 for k in ['MAE_m_course','RMSE_m_course','NLL_feet','CV_RMSE_m_course']:assert math.isfinite(float(r[k]))
assert sum(float(r['RMSE_m_course'])<float(r['CV_RMSE_m_course']) for r in final)==1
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
for name in ['report_blocks.json','professor_brief_blocks.json']:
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
brief_manifest=R/'report_source/final_professor_manifest.json'
if brief_manifest.exists():
 authority=json.loads(brief_manifest.read_text(encoding='utf-8'))
 assert hashlib.sha256((R/authority['authority']).read_bytes()).hexdigest()==authority['sha256']
 assert (R/'reports/professor_brief.docx').read_bytes()==(R/authority['authority']).read_bytes()
 if 'pdf_sha256' in authority:
  assert hashlib.sha256((R/'reports/professor_brief.pdf').read_bytes()).hexdigest()==authority['pdf_sha256']
 brief=json.loads((R/'report_source/professor_brief_blocks.json').read_text(encoding='utf-8'))
 refs=[b for b in brief if b.get('text','').startswith(tuple('['+str(i)+'] ' for i in range(1,9)))]
 assert len(refs)==authority['references']==8
print('PASS: notebook code/output preservation, selected interpretations, 12 final results, 30 successful trials, settings, figures and report data')
