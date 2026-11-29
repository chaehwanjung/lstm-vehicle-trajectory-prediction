"""Build the Korean report from committed evidence; never trains models."""
import argparse,json,os,shutil
from pathlib import Path
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
def build(source='report_blocks.json',basename='integrated_report'):
 blocks=json.loads((ROOT/'report_source'/source).read_text(encoding='utf-8'))
 doc=Document();sec=doc.sections[0]
 # 기존 과제1 보고서의 A4 연속 배치와 검정 글자를 따른다.
 sec.page_width=Cm(21);sec.page_height=Cm(29.7)
 sec.top_margin=Cm(1.8);sec.bottom_margin=Cm(1.8);sec.left_margin=Cm(2);sec.right_margin=Cm(2)
 sec.footer_distance=Cm(.8)
 font='맑은 고딕' if os.name=='nt' else 'Noto Sans CJK KR'
 for name in ['Normal','Title','Heading 1','Heading 2','Caption']:
  st=doc.styles[name];st.font.name=font;st.font.color.rgb=RGBColor(0,0,0)
  st._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),font)
  st.paragraph_format.widow_control=True
 st=doc.styles['Normal'];st.font.size=Pt(10.5);st.paragraph_format.line_spacing=1.28;st.paragraph_format.space_after=Pt(7)
 for name,size in [('Title',19),('Heading 1',14),('Heading 2',11.5)]:
  st=doc.styles[name];st.font.size=Pt(size);st.font.bold=True;st.paragraph_format.keep_with_next=True
  st.paragraph_format.space_before=Pt(13 if name!='Title' else 0);st.paragraph_format.space_after=Pt(7)
 doc.styles['Caption'].font.size=Pt(9)
 if basename=='professor_brief':
  sec.top_margin=Cm(1.6);sec.bottom_margin=Cm(1.6)
  st=doc.styles['Normal'];st.font.size=Pt(10);st.paragraph_format.line_spacing=1.1;st.paragraph_format.space_after=Pt(5)
  doc.styles['Title'].font.size=Pt(17)
  for name in ['Heading 1','Heading 2']:
   doc.styles[name].font.size=Pt(11.5);doc.styles[name].paragraph_format.space_before=Pt(8);doc.styles[name].paragraph_format.space_after=Pt(5)
 foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER
 fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');foot._p.append(fld)
 doc.core_properties.title='LSTM과 공간 상호작용을 이용한 차량 주행궤적 예측'
 doc.core_properties.author='교통물류데이터과학 및 인공지능 5조'
 md=[];table_no=0;fig_no=0
 for b in blocks:
  typ=b['type']
  if typ=='page_break':
   doc.add_page_break();md += ['---','']
  elif typ=='heading':
   lv=b['level'];doc.add_paragraph(b['text'],'Title' if lv==0 else 'Heading '+str(lv))
   md+=['#'*(lv+1)+' '+b['text'],'']
  elif typ=='paragraph':
   para=doc.add_paragraph(b['text']);md += [b['text'],'']
   if b['text'].startswith('['):
    for run in para.runs:run.font.size=Pt(9)
  elif typ=='figure':
   fig_no+=1;path=ROOT/b['path'];im=Image.open(path);w=min(b.get('width_cm',16.5),16.5);h=w*im.height/im.width
   if h>8.0:w*=8.0/h
   para=doc.add_paragraph();para.alignment=WD_ALIGN_PARAGRAPH.CENTER;para.paragraph_format.keep_with_next=True
   para.paragraph_format.space_before=Pt(6);para.paragraph_format.space_after=Pt(3)
   para.add_run().add_picture(str(path),width=Cm(w))
   cap=doc.add_paragraph(f'그림 {fig_no}  '+b['caption'],'Caption');cap.alignment=WD_ALIGN_PARAGRAPH.CENTER
   cap.paragraph_format.space_after=Pt(9)
   md += [f"![그림 {fig_no} {b['caption']}](../{b['path']})",'']
  elif typ=='table':
   table_no+=1;cap=doc.add_paragraph(f'표 {table_no}  '+b['title'],'Caption');cap.paragraph_format.keep_with_next=True
   cap.paragraph_format.space_before=Pt(4);cap.paragraph_format.space_after=Pt(4)
   cols=len(b['headers']);t=doc.add_table(rows=1,cols=cols);t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
   widths=b.get('widths') or [16.5/cols]*cols
   for col,w in zip(t.columns,widths):col.width=Cm(w)
   for i,values in enumerate([b['headers']]+b['rows']):
    row=t.rows[0] if i==0 else t.add_row()
    pr=row._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');pr.append(cant)
    if i==0:
     repeat=OxmlElement('w:tblHeader');pr.append(repeat)
    for j,value in enumerate(values):
     c=row.cells[j];c.width=Cm(widths[j]);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER;c.text=str(value)
     for p in c.paragraphs:
      p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3);p.paragraph_format.line_spacing=1.12
      p.paragraph_format.keep_with_next=(i==0)
      if cols>=5:p.alignment=WD_ALIGN_PARAGRAPH.CENTER
      for r in p.runs:r.font.size=Pt(9 if cols<6 else 8.5);r.font.bold=i==0
     cpr=c._tc.get_or_add_tcPr();m=OxmlElement('w:tcMar')
     for side in ['top','bottom','left','right']:
      x=OxmlElement('w:'+side);x.set(qn('w:w'),'85');x.set(qn('w:type'),'dxa');m.append(x)
     cpr.append(m);borders=OxmlElement('w:tcBorders')
     for side in ['top','bottom','left','right']:
      x=OxmlElement('w:'+side);x.set(qn('w:val'),'single');x.set(qn('w:sz'),'4');x.set(qn('w:color'),'B5B5B5');borders.append(x)
     cpr.append(borders)
     if i==0:
      shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'EFEFEF');cpr.append(shade)
   md += ['**표 '+str(table_no)+' '+b['title']+'**','', '| '+' | '.join(b['headers'])+' |','| '+' | '.join(['---']*cols)+' |']
   md += ['| '+' | '.join(str(x).replace('|','/').replace('\n','<br>') for x in row)+' |' for row in b['rows']]+['']
 for st in doc.styles:
  pr=st.element.find(qn('w:pPr'))
  if pr is not None:
   for e in list(pr.findall(qn('w:pBdr'))):pr.remove(e)
 for p in doc.paragraphs:
  if p._p.pPr is not None:
   for e in list(p._p.pPr.findall(qn('w:pBdr'))):p._p.pPr.remove(e)
 out=ROOT/'reports';out.mkdir(exist_ok=True)
 authority=ROOT/'report_source'/('final_author_edited.docx' if basename=='integrated_report' else 'final_professor_edited.docx')
 if authority.exists():
  # 사용자 최종 편집본은 재조판하지 않고 파일 전체를 그대로 배포한다.
  shutil.copyfile(authority,out/(basename+'.docx'))
 else:
  doc.save(out/(basename+'.docx'))
 (out/(basename+'.md')).write_text('\n'.join(md),encoding='utf-8')
 print('Built report:',len(blocks),'blocks;',table_no,'tables;',fig_no,'figures')
if __name__=='__main__':
 build()
 build('professor_brief_blocks.json','professor_brief')
