from .csp_lstm import *

"""과제② 팀 공동 추가 실험. 기존 전처리·분할을 고정하고 새 모델을 별도 폴더에 학습한다."""
from pathlib import Path
import json,copy,zipfile,hashlib
import numpy as np
import pandas as pd

class TeamSocialPoolingLSTM(SocialPoolingLSTM):
    def __init__(self,out_length,architecture,variant='full'):
        super().__init__(out_length,architecture)
        if variant not in ['full','no_social']:raise ValueError('주변정보 실험 구분 확인')
        self.variant=variant
    def encode(self,hist,nbrs,mask):
        # 파라미터 수·CNN·Decoder를 유지하고 주변차량 관측만 제거한다.
        # CNN 편향 등 상수 문맥은 남으므로 별도 기본LSTM과 동일한 구조라고 부르지 않는다.
        if self.variant=='full':return super().encode(hist,nbrs,mask)
        _,(hidden,_)=self.enc_lstm(self.act(self.ip_emb(hist)))
        ego=self.dropout(self.act(self.dyn_emb(hidden[-1])))
        # 이웃dropout과동일한난수소비만유지한다. 이웃좌표·마스크값은문맥에사용하지않는다.
        if nbrs.shape[1]:self.dropout(hist.new_zeros((nbrs.shape[1],self.enc_size)))
        social=hist.new_zeros(mask.shape).permute(0,3,2,1)
        social=self.soc_maxpool(self.act(self.conv_3x1(self.act(self.soc_conv(social)))))
        social=self.dropout(social.reshape(hist.shape[1],self.soc_size))
        context=torch.cat([social,ego],dim=1)
        return context,torch.softmax(self.op_lat(context),1),torch.softmax(self.op_lon(context),1)

def train_team_experiment(row,root,settings,architecture,data_root=None):
    """한 조건 학습. last로 중단 지점 복원, best는 본학습 검증 혼합 NLL 최저 모델."""
    key=row['dataset'];out=Path(root)/'experiments'/row['experiment'];out.mkdir(parents=True,exist_ok=True)
    cfg=experiment_config(row,settings,architecture,root,data_root);sig=fingerprint(cfg);cfgpath=out/'config.json'
    if cfgpath.exists() and json.loads(cfgpath.read_text(encoding='utf-8'))['fingerprint']!=sig:
        raise ValueError('기존 실험과 설정이 다릅니다. RUN_NAME 변경 필요')
    json_write(cfgpath,{'fingerprint':sig,**cfg})
    complete=out/'complete.json'
    if complete.exists():
        if not (out/'best.pt').is_file() or not (out/'history.csv').is_file():
            raise FileNotFoundError('완료 기록은 있으나 모델/로그가 없습니다. 결과 폴더를 확인하세요.')
        print(row['experiment'],'완료 모델 재사용');return json.loads(complete.read_text(encoding='utf-8'))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');seed_everything(settings['seed'])
    model=TeamSocialPoolingLSTM(row['out_length'],architecture,row['variant']).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'])
    val=create_loader(Path(data_root or root)/'prepared'/key,key,row['history_seconds'],row['future_seconds'],'val',architecture,settings['batch_size'])
    history=[];start=0;best=float('inf');best_epoch=None
    if (out/'last.pt').exists():
        # 본 노트북이 생성한 신뢰 가능한 checkpoint만 로드.
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        if state['fingerprint']!=sig:raise ValueError('체크포인트 설정 불일치')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        for st in optimizer.state.values():
            for k,v in st.items():
                if torch.is_tensor(v):st[k]=v.to(device)
        history=state['history'];start=state['epoch']+1;best=state['best'];best_epoch=state['best_epoch']
        torch.set_rng_state(state['torch_rng']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        if device.type=='cuda' and state.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
        print('체크포인트에서 재개:',start,'epoch')
    epochs=settings['pretrain_epochs']+settings['main_epochs']
    train=create_loader(Path(data_root or root)/'prepared'/key,key,row['history_seconds'],row['future_seconds'],'train',architecture,settings['batch_size'],True,settings['seed'])
    # 중단 재개 시 다음 epoch부터 수행하며 epoch별 배치 순서도 고정한다.
    for epoch in range(start,epochs):
        phase='pretrain' if epoch<settings['pretrain_epochs'] else 'main'
        train.generator.manual_seed(settings['seed']+epoch)
        model.train();total=0.;count=0;tic=time.time()
        for raw in train:
            hist,nbr,mask,lat,lon,fut,op,meta=to_device(raw,device);valid=op[...,0]
            pred,lp,lop=model(hist,nbr,mask,lat,lon)
            perpoint=(pred[...,:2]-fut).square().sum(-1) if phase=='pretrain' else gaussian_nll(pred,fut)
            loss=(perpoint*valid).sum()/valid.sum()
            # 본학습은 궤적NLL에 행동분류BCE를 추가한다. 검증 혼합NLL과 절댓값이 같은 손실은 아니다.
            if phase=='main':loss=loss+nn.functional.binary_cross_entropy(lp,lat)+nn.functional.binary_cross_entropy(lop,lon)
            if not torch.isfinite(loss):raise FloatingPointError('학습 손실 비정상. 학습률/좌표/환경 출력 확인 필요')
            optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True);optimizer.step()
            total+=float(loss.detach())*len(lat);count+=len(lat)
        score=validation_pass(model,val,device,phase)
        record={'epoch':epoch+1,'phase':phase,'train_loss':total/count,'val_loss':score,'seconds':time.time()-tic}
        history.append(record);pd.DataFrame(history).to_csv(out/'history.csv',index=False,encoding='utf-8-sig')
        # 마지막 epoch가 아니라 검증 혼합NLL이 가장 낮은 본학습 가중치를 보존한다.
        if phase=='main' and score<best:
            best=score;best_epoch=epoch+1
            torch.save({'fingerprint':sig,'model':model.state_dict(),'epoch':epoch+1,'validation_nll':best,'config':cfg},out/'best.tmp')
            os.replace(out/'best.tmp',out/'best.pt')
        state={'fingerprint':sig,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'history':history,
            'best':best,'best_epoch':best_epoch,'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),
            'numpy_rng':np.random.get_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}
        temporary=out/'last.tmp';torch.save(state,temporary);os.replace(temporary,out/'last.pt')
        print(f"{row['experiment']} {epoch+1}/{epochs} {phase}: train={total/count:.4f}, val={score:.4f}, {record['seconds']:.1f}s",flush=True)
    if best_epoch is None:raise ValueError('본학습 epoch가 1 이상 필요합니다.')
    result={'experiment':row['experiment'],'dataset':key,'history_seconds':row['history_seconds'],'future_seconds':row['future_seconds'],
        'best_epoch':best_epoch,'validation_nll_feet':best,'parameters':sum(p.numel() for p in model.parameters()),'fingerprint':sig,'completed_epochs':epochs}
    json_write(complete,result);del model,optimizer
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return result


def evaluate_team_experiment(row,root,architecture,batch_size=128,split='test',data_root=None):
    """MAP 행동 궤적의 MAE/RMSE, 혼합분포 NLL. 평가에는 실제 행동 라벨을 입력하지 않음."""
    if split not in ['val','test']:raise ValueError('평가는 val 또는 test만 허용')
    key=row['dataset'];out=Path(root)/'experiments'/row['experiment'];device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg=json.loads((out/'config.json').read_text(encoding='utf-8'))
    if cfg['architecture']!=architecture:raise ValueError('학습 구조와 평가 구조 불일치')
    if cfg['condition'] != dict(row):raise ValueError('학습 조건과 평가 조건 불일치')
    prepared_manifest=json.loads((Path(data_root or root)/'prepared'/key/'manifest.json').read_text(encoding='utf-8'))
    if cfg['prepared_fingerprint'] != prepared_manifest['fingerprint']:raise ValueError('학습 자료와 평가 자료 불일치')
    if not (out/'complete.json').is_file():raise RuntimeError('학습 완료 모델만 평가할 수 있습니다.')
    state=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    if state['fingerprint']!=cfg['fingerprint']:raise ValueError('다른 실험 가중치입니다.')
    model=TeamSocialPoolingLSTM(row['out_length'],architecture,row['variant']).to(device);model.load_state_dict(state['model']);model.eval()
    loader=create_loader(Path(data_root or root)/'prepared'/key,key,row['history_seconds'],row['future_seconds'],split,architecture,batch_size)
    nf=int(row['out_length']);sums=np.zeros((4,nf));counts=np.zeros(nf);preds=[];actuals=[];histories=[];metadata=[]
    with torch.no_grad():
        for raw in loader:
            hist,nbr,mask,lat,lon,fut,op,meta=to_device(raw,device)
            modes,lp,lop=model(hist,nbr,mask,all_modes=True);pred=select_map(modes,lp,lop)[...,:2]
            err=pred-fut;valid=op[...,0];mix=mixture_nll(modes,lp,lop,fut)
            # 일정속도는 최근 관측 1초의 변위로만 추정. 미래 정답 미사용.
            # 데이터별 관측 간격을 고려해 최근1초에 해당하는 과거 시점 수를 계산한다.
            nback=round(1/(SPECS[key]['ds']/SPECS[key]['fps']))
            velocity=hist[-1]-hist[-1-nback]
            times=torch.arange(1,nf+1,device=device)*row['dt_seconds']
            cv=hist[-1:]+times[:,None,None]*velocity[None]
            metrics=[err.square().sum(-1),err.abs().sum(-1),mix,(cv-fut).square().sum(-1)]
            for i,m in enumerate(metrics):sums[i]+=(m*valid).sum(1).cpu().numpy()
            counts+=valid.sum(1).cpu().numpy()
            preds.append(pred.permute(1,0,2).cpu().numpy());actuals.append(fut.permute(1,0,2).cpu().numpy());histories.append(hist.permute(1,0,2).cpu().numpy());metadata.append(meta.numpy())
    if (counts==0).any():raise ValueError('일부 미래 시점에 평가 샘플이 없습니다.')
    pertime=pd.DataFrame({'seconds':np.arange(1,nf+1)*row['dt_seconds'],'count':counts.astype(int),
        'rmse_m':np.sqrt(sums[0]/counts)*FT_TO_M,'mae_m':sums[1]/counts*FT_TO_M,
        'nll_feet':sums[2]/counts,'cv_rmse_m':np.sqrt(sums[3]/counts)*FT_TO_M})
    if not np.isfinite(pertime.to_numpy()).all():raise FloatingPointError('평가 결과 비정상')
    pertime.to_csv(out/f'{split}_metrics_by_time.csv',index=False,encoding='utf-8-sig')
    # 전체구간과 시점별 평균 RMSE는 서로 다르므로 둘 다 명확한 이름으로 저장.
    result={'experiment':row['experiment'],'dataset':key,'history_seconds':row['history_seconds'],'future_seconds':row['future_seconds'],
        f'{split}_vehicles':int(np.unique(np.concatenate(metadata)[:,0]).size),f'{split}_anchors':len(loader.dataset),
        'MAE_m_course':float(pertime.mae_m.mean()),'RMSE_m_course':float(pertime.rmse_m.mean()),
        'RMSE_m_global':float(np.sqrt(sums[0].sum()/counts.sum())*FT_TO_M),'NLL_feet':float(pertime.nll_feet.mean()),
        'CV_RMSE_m_course':float(pertime.cv_rmse_m.mean())}
    if split=='test':
        np.savez_compressed(out/'test_predictions.npz',predicted_ft=np.concatenate(preds),actual_ft=np.concatenate(actuals),observed_ft=np.concatenate(histories),metadata=np.concatenate(metadata))
    json_write(out/f'{split}_summary.json',result);return result


def team_signature(settings,architecture,purpose,source_fingerprint):
    return {'version':'team-joint-v1','source_data_fingerprint':source_fingerprint,'architecture_base':architecture,
        'regularization_dropouts':[0.,.1,.3],'regularization_seeds':[42,123],'regularization_condition':'H3/F5',
        'training':settings,'variants':['full','no_social'],'purpose_horizons':purpose,
        'analysis_thresholds':{'stopped_speed_mps':.5,'heading_speed_mps':.5,'speed_change_mps':2.,'turn_degrees':30.},
        'selection':'검증만 사용;자료·seed별NLL평균순위→RMSE평균순위→MAE평균순위→작은dropout',
        'test_scope':'이미 확인한 시험 차량·시점을 재사용하는 사후 추가 실험. 새 독립 시험 아님.'}

def require_unopened(root):
    if (Path(root)/'test_opened.json').exists():raise RuntimeError('시험평가 후에는재튜닝·재선정하지 않습니다. analyze/export만 실행하세요.')

def read_team_plan(root):
    obj=json.loads((Path(root)/'plan.json').read_text(encoding='utf-8'))
    if obj.get('fingerprint')!=fingerprint({k:v for k,v in obj.items() if k!='fingerprint'}):raise ValueError('고정계획파일이변경됐습니다.')
    validate_plan_budget(obj['training']);return obj

def condition_variant(row,variant):
    return {**row,'variant':variant} # 이 값이 config fingerprint에 포함돼 다른 ablation 모델 재사용을 막는다.

def architecture_drop(base,dropout):return {**base,'dropout':float(dropout)}

def validate_plan_budget(settings):
    if settings.get('pretrain_epochs')!=5 or settings.get('main_epochs')!=50:raise ValueError('최종·Dropout비교 모두 사전5＋본50을 고정합니다.')

def audit_and_freeze(source,root,settings,purpose):
    source,root=Path(source).resolve(),Path(root).resolve()
    if source==root or source in root.parents or root in source.parents:raise ValueError('원본과별도형제폴더를사용하세요.')
    validate_plan_budget(settings);require_unopened(root)
    selection=load_final_selection(source);protocol=json.loads((source/'data_protocol.json').read_text(encoding='utf-8'))
    arch=selection['winner']['architecture'];conditions=build_condition_table()
    audit=[];source_hashes={};speed_thresholds={}
    for key,spec in SPECS.items():
        folder=source/'prepared'/key;ids=json.loads((folder/'split_ids.json').read_text(encoding='utf-8'))
        sets=[set(ids[k]) for k in ['train','val','test']]
        if any(sets[i]&sets[j] for i,j in [(0,1),(0,2),(1,2)]):raise ValueError('차량 분할 중첩')
        if sum(map(len,sets))<100:raise ValueError('데이터별최소100대미달')
        with (folder/'tracks.pkl').open('rb') as f:tracks=pickle.load(f)
        for name,part in [('train','Train'),('val','Val'),('test','Test')]:
            a=np.load(folder/f'{part}Set_traj.npy')
            if a.ndim!=2 or a.shape[1]!=47 or not np.isfinite(a).all():raise ValueError('자료47열·유한값확인')
            if set(a[:,1].astype(int))!=set(ids[name]):raise ValueError('전처리자료와차량분할불일치')
            if 0 in set(a[:,1].astype(int)):raise ValueError('ID0과빈이웃표시충돌')
            if len(np.unique(a[:,[1,2]],axis=0))!=len(a):raise ValueError('중복기준시점')
            # 최대 H5/F5를 모든 조건에서 만족하는지 확인한다.
            for row in a:
                tr=tracks[int(row[1])];i=int(np.searchsorted(tr[:,0],row[2]));lo=i-6*spec['fps'];hi=i+5*spec['fps']
                if lo<0 or hi>=len(tr) or tr[i,0]!=row[2] or not np.all(np.diff(tr[lo:hi+1,0])==1):raise ValueError('시간범위·연속프레임불일치')
                if tuple(row[6:8].astype(int))!=make_labels(tr,i,key):raise ValueError('저장라벨과수정매핑불일치')
            counts={int(k):int(v) for k,v in zip(*np.unique(a[:,6].astype(int),return_counts=True))}
            audit.append({'dataset':key,'split':name,'vehicles':len(ids[name]),'anchors':len(a),'label_counts':json.dumps(counts),'majority_fraction':max(counts.values())/len(a)})
            if name=='train':
                speeds=[]
                for row in a:
                    tr=tracks[int(row[1])];i=int(np.searchsorted(tr[:,0],row[2]));speeds.append(float(np.linalg.norm(tr[i,2:4]-tr[i-spec['fps'],2:4])*FT_TO_M))
                speed_thresholds[key]=float(np.median(speeds))
        source_hashes[key]={f:file_sha256(folder/f) for f in ['manifest.json','split_ids.json','tracks.pkl','TrainSet_traj.npy','ValSet_traj.npy','TestSet_traj.npy']}
        del tracks
    plan=team_signature(settings,arch,purpose,protocol['fingerprint']);plan.update(source_hashes=source_hashes,train_speed_medians=speed_thresholds)
    plan['fingerprint']=fingerprint(plan);root.mkdir(parents=True,exist_ok=True)
    previous=root/'plan.json'
    if previous.exists() and json.loads(previous.read_text(encoding='utf-8'))!=plan:raise ValueError('고정계획과다릅니다.원본결과를덮어쓰지마세요.')
    for name in ['results','decisions','feedback','regularization','final']:(root/name).mkdir(exist_ok=True)
    json_write(previous,plan);pd.DataFrame(audit).to_csv(root/'results'/'data_audit.csv',index=False,encoding='utf-8-sig')
    conditions.to_csv(root/'results'/'conditions.csv',index=False,encoding='utf-8-sig')
    return pd.DataFrame(audit)

def check_source(source,plan):
    # audit 후의설정·데이터 교체를 검출한다. 원본파일에는 쓰지 않는다.
    for key,hashes in plan['source_hashes'].items():
        for name,digest in hashes.items():
            if file_sha256(Path(source)/'prepared'/key/name)!=digest:raise ValueError('audit 이후원본자료가변경됐습니다.')

def regularization_jobs(root,plan):
    jobs=[]
    for dropout in plan['regularization_dropouts']:
        for seed in plan['regularization_seeds']:
            folder=Path(root)/'regularization'/f'drop_{dropout:g}'/f'seed_{seed}'
            for row in build_condition_table().query('history_seconds==3 and future_seconds==5').to_dict('records'):
                jobs.append((condition_variant(row,'full'),folder,{**plan['training'],'seed':seed},architecture_drop(plan['architecture_base'],dropout)))
    return jobs

def run_regularization(source,root,limit=1):
    require_unopened(root);plan=read_team_plan(root);check_source(source,plan);ran=0;records=[]
    for row,folder,settings,arch in regularization_jobs(root,plan):
        exists=(folder/'experiments'/row['experiment']/'complete.json').exists()
        if not exists and limit is not None and ran>=limit:continue
        train_team_experiment(row,folder,settings,arch,data_root=source)
        result=evaluate_team_experiment(row,folder,arch,split='val',data_root=source)
        records.append({**result,'dropout':arch['dropout'],'seed':settings['seed']});ran+=int(not exists)
    df=pd.DataFrame(records);df.to_csv(Path(root)/'results'/'regularization_results.csv',index=False,encoding='utf-8-sig')
    print('Dropout비교 완료:',len(records),'/18; 남은:',18-len(records));return df

def lock_dropout(root):
    require_unopened(root);root=Path(root);plan=read_team_plan(root);df=pd.read_csv(root/'results'/'regularization_results.csv')
    expected={(d,s,k) for d in plan['regularization_dropouts'] for s in plan['regularization_seeds'] for k in SPECS}
    if len(df)!=18 or set(zip(df.dropout,df.seed,df.dataset))!=expected:raise RuntimeError('18개검증학습을모두완료하세요.')
    metrics=['NLL_feet','RMSE_m_course','MAE_m_course']
    if not np.isfinite(df[metrics]).all().all():raise ValueError('검증값비정상')
    rankcols=[]
    for m in metrics:
        col=m+'_rank';df[col]=df.groupby(['dataset','seed'])[m].rank(method='average');rankcols.append(col)
    ranking=df.groupby('dropout')[rankcols].mean().reset_index().sort_values(rankcols+['dropout'])
    winner=float(ranking.iloc[0].dropout)
    obj={'plan_fingerprint':plan['fingerprint'],'dropout':winner,'architecture':architecture_drop(plan['architecture_base'],winner),'training':plan['training'],'ranking':ranking.to_dict('records'),'selection':'검증NLL순위;시험미사용'}
    dest=root/'decisions'/'dropout_locked.json'
    if dest.exists() and json.loads(dest.read_text(encoding='utf-8'))!=obj:raise ValueError('기존선정과불일치')
    json_write(dest,obj);return ranking

def final_jobs(root,selection):
    for variant in ['full','no_social']:
        for row in build_condition_table().to_dict('records'):
            yield condition_variant(row,variant),Path(root)/'final'/variant,selection['training'],selection['architecture']

def run_final_training(source,root,limit=1):
    require_unopened(root);plan=read_team_plan(root);check_source(source,plan)
    selected=json.loads((Path(root)/'decisions'/'dropout_locked.json').read_text(encoding='utf-8'));ran=0;rows=[]
    for row,folder,settings,arch in final_jobs(root,selected):
        if row['variant']=='full' and row['history_seconds']==3 and row['future_seconds']==5:
            import shutil
            origin=Path(root)/'regularization'/f'drop_{selected["dropout"]:g}'/f'seed_{settings["seed"]}'/'experiments'/row['experiment']
            target=folder/'experiments'/row['experiment']
            expected=experiment_config(row,settings,arch,folder,data_root=source)
            if not target.exists():
                cfg=json.loads((origin/'config.json').read_text(encoding='utf-8'))
                if cfg['fingerprint']!=fingerprint(expected):raise ValueError('선정trial과최종학습조건불일치')
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(origin,target)
                json_write(target/'reused_from.json',{'source':str(origin),'reason':'동일자료·구조·학습조건·seed·예산'})
        exists=(folder/'experiments'/row['experiment']/'complete.json').exists()
        if not exists and limit is not None and ran>=limit:continue
        result=train_team_experiment(row,folder,settings,arch,data_root=source);rows.append({**result,'variant':row['variant']});ran+=int(not exists)
    df=pd.DataFrame(rows);df.to_csv(Path(root)/'results'/'training_status.csv',index=False,encoding='utf-8-sig')
    print('최종학습 완료:',len(rows),'/24; 남은:',24-len(rows));return df

def validate_and_select(source,root):
    require_unopened(root);root=Path(root);plan=read_team_plan(root);check_source(source,plan)
    sel=json.loads((root/'decisions'/'dropout_locked.json').read_text(encoding='utf-8'));rows=[]
    for row,folder,settings,arch in final_jobs(root,sel):
        done=folder/'experiments'/row['experiment']/'complete.json'
        if not done.exists():raise RuntimeError('full12개와no_social12개를모두학습하세요.')
        info=json.loads(done.read_text(encoding='utf-8'))
        if info['completed_epochs']!=55:raise RuntimeError('총55에폭완료필요')
        result=evaluate_team_experiment(row,folder,arch,split='val',data_root=source);rows.append({**result,'variant':row['variant']})
    df=pd.DataFrame(rows);df.to_csv(root/'results'/'validation_results.csv',index=False,encoding='utf-8-sig')
    # 두도로유형 대표설정은 full모델의 검증표로선정. no_social은주변정보제거효과분석용이다.
    picks=[];full=df[df.variant=='full'].copy()
    for family,keys in [('highway',['US101','I80']),('roundabout',['CitySim'])]:
        part=full[full.dataset.isin(keys)&(full.future_seconds==plan['purpose_horizons'][family])].copy();cols=[]
        for m in ['NLL_feet','RMSE_m_course','MAE_m_course']:
            part[m+'_rank']=part.groupby('dataset')[m].rank(method='average');cols.append(m+'_rank')
        ranking=part.groupby('history_seconds')[cols].mean().reset_index().sort_values(cols+['history_seconds']);h=int(ranking.iloc[0].history_seconds)
        picks.append({'road_type':family,'history_seconds':h,'future_seconds':plan['purpose_horizons'][family],'experiments':[f'{k}_H{h}_F{plan["purpose_horizons"][family]}' for k in keys]})
    packet={'plan_fingerprint':plan['fingerprint'],'dropout':sel['dropout'],'road_models':picks,'actual_weights':3,'test_used_for_selection':False}
    dest=root/'decisions'/'final_locked.json'
    if dest.exists() and json.loads(dest.read_text(encoding='utf-8'))!=packet:raise ValueError('대표설정변경금지')
    json_write(dest,packet);return df,pd.DataFrame(picks)

def test_locked(source,root):
    root=Path(root);plan=read_team_plan(root);check_source(source,plan)
    locked=json.loads((root/'decisions'/'final_locked.json').read_text(encoding='utf-8'))
    if locked['plan_fingerprint']!=plan['fingerprint']:raise ValueError('계획불일치')
    sel=json.loads((root/'decisions'/'dropout_locked.json').read_text(encoding='utf-8'))
    json_write(root/'test_opened.json',{'plan_fingerprint':plan['fingerprint'],'scope':plan['test_scope']})
    rows=[]
    for row,folder,settings,arch in final_jobs(root,sel):
        result=evaluate_team_experiment(row,folder,arch,split='test',data_root=source);rows.append({**result,'variant':row['variant']})
        pd.DataFrame(rows).to_csv(root/'results'/'test_results.csv',index=False,encoding='utf-8-sig')
    return pd.DataFrame(rows)

def course_metrics_np(pred,true):
    err=(pred-true)*FT_TO_M
    return {'MAE_m_course':float(np.abs(err).sum(-1).mean()),'RMSE_m_course':float(np.sqrt(np.square(err).sum(-1).mean(0)).mean()),'RMSE_m_global':float(np.sqrt(np.square(err).sum(-1).mean()))}

def analyze_saved(source,root):
    root=Path(root);plan=read_team_plan(root);check_source(source,plan);test=pd.read_csv(root/'results'/'test_results.csv')
    if len(test)!=24:raise RuntimeError('24조건시험평가완료필요')
    per_time=[];direction=[];groups=[];convergence=[];paired=[]
    for key in SPECS:
        with (Path(source)/'prepared'/key/'tracks.pkl').open('rb') as f:tracks=pickle.load(f)
        case_reference=None
        for cond in build_condition_table().query('dataset==@key').to_dict('records'):
            arrays={}
            for variant in ['full','no_social']:
                folder=root/'final'/variant/'experiments'/cond['experiment']
                with np.load(folder/'test_predictions.npz') as z:arrays[variant]={k:z[k].copy() for k in z.files}
                a=arrays[variant];pred=a['predicted_ft'];true=a['actual_ft'];obs=a['observed_ft'];meta=a['metadata'];err=(pred-true)*FT_TO_M
                assert len(np.unique(meta,axis=0))==len(meta)
                if variant=='full':
                    if case_reference is None:case_reference={k:a[k].copy() for k in ['metadata','actual_ft','observed_ft']}
                    else:
                        if not np.array_equal(meta,case_reference['metadata']):raise ValueError('관측·예측길이간평가사례불일치')
                        common_future=min(true.shape[1],case_reference['actual_ft'].shape[1]);common_past=min(obs.shape[1],case_reference['observed_ft'].shape[1])
                        if not np.array_equal(true[:,:common_future],case_reference['actual_ft'][:,:common_future]) or not np.array_equal(obs[:,-common_past:],case_reference['observed_ft'][:,-common_past:]):raise ValueError('시간길이간공통정답·과거불일치')
                metrics=course_metrics_np(pred,true);row=test[(test.experiment==cond['experiment'])&(test.variant==variant)].iloc[0]
                for m,v in metrics.items():
                    if not np.isclose(v,row[m],atol=2e-5,rtol=2e-5):raise ValueError('예측배열과시험지표불일치')
                pt=pd.read_csv(folder/'test_metrics_by_time.csv').rename(columns={'seconds':'time_seconds'});pt['variant']=variant;pt['dataset']=key;pt['experiment']=cond['experiment'];pt['history_seconds']=cond['history_seconds'];pt['future_seconds']=cond['future_seconds'];per_time.append(pt)
                hist=pd.read_csv(folder/'history.csv');main=hist[hist.phase=='main'];best=main.loc[main.val_loss.idxmin()]
                convergence.append({'experiment':cond['experiment'],'variant':variant,'best_epoch':int(best.epoch),'last_epoch':int(hist.epoch.max()),'best_val_nll':float(best.val_loss),'last_val_nll':float(main.iloc[-1].val_loss),'last_minus_best_nll':float(main.iloc[-1].val_loss-best.val_loss),'last5_std':float(main.val_loss.tail(5).std()),'best_at_end':bool(best.epoch==hist.epoch.max())})
                nback=round(1/cond['dt_seconds']);v=(obs[:,-1]-obs[:,-1-nback])*FT_TO_M;speed=np.linalg.norm(v,axis=1)
                end_v=(true[:,-1]-true[:,-1-nback])*FT_TO_M;end_speed=np.linalg.norm(end_v,axis=1);heading_ok=speed>=.5
                unit=v/np.maximum(speed[:,None],1e-12);long=(err*unit[:,None,:]).sum(-1);lat=err[:,:,0]*unit[:,None,1]-err[:,:,1]*unit[:,None,0]
                direction.append({'dataset':key,'experiment':cond['experiment'],'variant':variant,'axis':'고정x','cases':len(meta),'RMSE_m':float(np.sqrt((err[:,:,0]**2).mean()))})
                direction.append({'dataset':key,'experiment':cond['experiment'],'variant':variant,'axis':'고정y','cases':len(meta),'RMSE_m':float(np.sqrt((err[:,:,1]**2).mean()))})
                for label,values in [('관측진행방향 종방향',long),('관측진행방향 횡방향',lat)]:
                    direction.append({'dataset':key,'experiment':cond['experiment'],'variant':variant,'axis':label,'cases':int(heading_ok.sum()),'RMSE_m':float(np.sqrt((values[heading_ok]**2).mean())) if heading_ok.any() else np.nan})
                # 회전교차로의 진행방향축은 기준시점축이다. 미래경로를 따라 회전시킨 축이 아니다.
                angle=np.degrees(np.arctan2(v[:,0]*end_v[:,1]-v[:,1]*end_v[:,0],(v*end_v).sum(1)))
                moving=heading_ok&(end_speed>=.5);threshold=plan['train_speed_medians'][key]
                masks={'정지관측':speed<.5,'비정지관측':speed>=.5,'학습중앙값미만속도':speed<threshold,'학습중앙값이상속도':speed>=threshold,'속도변화2초과':np.abs(end_speed-speed)>2,'속도변화2이하':np.abs(end_speed-speed)<=2,'선회30도초과':moving&(np.abs(angle)>30),'선회30도이하':moving&(np.abs(angle)<=30)}
                if key!='CitySim':
                    change=[]
                    for vid,t in meta:
                        tr=tracks[int(vid)];i=np.searchsorted(tr[:,0],t);j=np.searchsorted(tr[:,0],t+cond['future_seconds']*SPECS[key]['fps']);change.append(bool(np.any(tr[i:j+1,1]!=tr[i,1])))
                    masks['미래차로변화']=np.asarray(change);masks['미래차로유지']=~np.asarray(change)
                for group,mask in masks.items():
                    if mask.any():groups.append({'dataset':key,'experiment':cond['experiment'],'variant':variant,'group':group,'cases':int(mask.sum()),'vehicles':int(len(np.unique(meta[mask,0]))),**course_metrics_np(pred[mask],true[mask])})
            for name in ['actual_ft','observed_ft','metadata']:
                if not np.array_equal(arrays['full'][name],arrays['no_social'][name]):raise ValueError('주변정보유무실험의동일사례정답불일치')
            full=course_metrics_np(arrays['full']['predicted_ft'],arrays['full']['actual_ft']);none=course_metrics_np(arrays['no_social']['predicted_ft'],arrays['no_social']['actual_ft'])
            paired.append({'dataset':key,'experiment':cond['experiment'],'full_RMSE_m':full['RMSE_m_course'],'no_social_RMSE_m':none['RMSE_m_course'],'full_minus_no_social_m':full['RMSE_m_course']-none['RMSE_m_course']})
        del tracks
    outputs={'per_timestep_all.csv':pd.concat(per_time,ignore_index=True),'directional_errors.csv':pd.DataFrame(direction),'scenario_errors.csv':pd.DataFrame(groups),'convergence.csv':pd.DataFrame(convergence),'social_ablation_pairs.csv':pd.DataFrame(paired)}
    # 같은예측시점에서비교한다. F3/F5 구간전체평균의차이와별개다.
    frames=outputs['per_timestep_all.csv'];common=[]
    for variant in ['full','no_social']:
        for key in SPECS:
            for h in [3,5]:
                for sec in [1,2,3]:
                    sub=frames[(frames.variant==variant)&(frames.dataset==key)&(frames.history_seconds==h)&np.isclose(frames.time_seconds,sec)]
                    if len(sub)!=2:raise ValueError('공통시점지표불일치')
                    a=sub[sub.future_seconds==3].iloc[0];b=sub[sub.future_seconds==5].iloc[0]
                    common.append({'variant':variant,'dataset':key,'history_seconds':h,'time_seconds':sec,'F3_rmse_m':a.rmse_m,'F5_rmse_m':b.rmse_m,'F5_minus_F3_m':b.rmse_m-a.rmse_m})
    outputs['same_time_future.csv']=pd.DataFrame(common)
    same_history=[]
    for variant in ['full','no_social']:
        for key in SPECS:
            for future in [3,5]:
                for sec in range(1,future+1):
                    part=frames[(frames.variant==variant)&(frames.dataset==key)&(frames.future_seconds==future)&np.isclose(frames.time_seconds,sec)]
                    if len(part)!=2:raise ValueError('과거길이공통시점비교불일치')
                    a=part[part.history_seconds==3].iloc[0];b=part[part.history_seconds==5].iloc[0]
                    same_history.append({'variant':variant,'dataset':key,'future_seconds':future,'time_seconds':sec,'H3_rmse_m':a.rmse_m,'H5_rmse_m':b.rmse_m,'H5_minus_H3_m':b.rmse_m-a.rmse_m})
    outputs['same_time_history.csv']=pd.DataFrame(same_history)
    for name,df in outputs.items():df.to_csv(root/'results'/name,index=False,encoding='utf-8-sig')
    import matplotlib.pyplot as plt
    for variant in ['full','no_social']:
        fig,axes=plt.subplots(1,3,figsize=(14,4))
        for ax,key in zip(axes,SPECS):
            for (h,f),sub in frames[(frames.variant==variant)&(frames.dataset==key)].groupby(['history_seconds','future_seconds']):ax.plot(sub.time_seconds,sub.rmse_m,label=f'H{h}/F{f}')
            ax.set(title=key,xlabel='Future time (s)',ylabel='RMSE (m)');ax.grid(alpha=.2);ax.legend()
        fig.tight_layout();fig.savefig(root/'results'/f'{variant}_time_errors.png',dpi=160);plt.show();plt.close(fig)
    # 학습손실 NLL+BCE와 검증 혼합NLL은 같은 목적함수값이 아니므로 그 차이를 과적합 크기로 계산하지 않는다.
    for variant in ['full','no_social']:
        for cond in build_condition_table().to_dict('records'):
            folder=root/'final'/variant/'experiments'/cond['experiment'];hist=pd.read_csv(folder/'history.csv')
            fig,axes=plt.subplots(1,2,figsize=(11,3.6))
            for ax,phase in zip(axes,['pretrain','main']):
                part=hist[hist.phase==phase];ax.plot(part.epoch,part.train_loss,label='Train MSE' if phase=='pretrain' else 'Train NLL+BCE');ax.plot(part.epoch,part.val_loss,label='Validation MSE' if phase=='pretrain' else 'Validation mixture NLL')
                ax.set(xlabel='Epoch',ylabel='Loss',title=phase);ax.legend();ax.grid(alpha=.2)
            fig.suptitle(cond['experiment']+' / '+variant);fig.tight_layout();fig.savefig(folder/'learning_curve.png',dpi=150);plt.close(fig)
            plot_test_outputs(root/'final'/variant,cond);plt.close('all')
    json_write(root/'feedback'/'analysis_scope.json',{'all_test_conditions':24,'full_required_conditions':12,'extra_ablation_conditions':12,'new_independent_test':False,'thresholds':plan['analysis_thresholds'],'direction_axis':'기준시점 최근1초관측속도의방향;저속0.5m/s미만은회전축분석제외','scenario_groups_overlap':True,'causal_or_safety_effect_proven':False,'all_outputs_new_training_only':True})
    return outputs

def export_joint(root):
    root=Path(root);dest=root/'team_joint_share.zip'
    if not (root/'results'/'test_results.csv').exists():raise RuntimeError('시험평가완료후내보내세요.')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for path in root.rglob('*'):
            if path.is_file() and path.suffix in ['.json','.csv','.png'] and path!=dest:z.write(path,path.relative_to(root))
    print('가중치·예측NPZ는 Drive에 별도 유지:',root);return dest
