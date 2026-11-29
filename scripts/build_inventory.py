"""Index committed project materials without reading external data or starting training."""
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parents[1]
files=[]
for folder in ['notebooks','src','results','assets','reports','report_source','docs','data']:
 for p in sorted((R/folder).rglob('*')):
  if not p.is_file() or p.name=='repository_inventory.json' or '__pycache__' in p.parts:continue
  files.append({'path':p.relative_to(R).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest()})
counts={folder:sum(x['path'].startswith(folder+'/') for x in files) for folder in ['notebooks','src','results','assets','reports','report_source','docs','data']}
(R/'results/repository_inventory.json').write_text(json.dumps({'scope':'코드·저장 결과·원본 그림·보고서·데이터 다운로드 목록. 모델 학습을 실행하지 않음.','counts':counts,'files':files},ensure_ascii=False,indent=2),encoding='utf-8')
print('Indexed project materials:',len(files),'files;',counts)
