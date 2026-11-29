from .csp_lstm import *

"""기존 공통 모델 정의 다음에 실행하는 보완 함수. 원본 실행 폴더는 읽기만 한다."""
import shutil
import zipfile
from datetime import datetime, timezone


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def ensure_separate(source, target):
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target or source in target.parents or target in source.parents:
        raise ValueError('기존 결과와 보완 결과는 서로 포함되지 않는 별도 폴더여야 합니다.')


def load_baseline(source):
    """시험 점수는 읽지 않고 기존 검증 선택·12조건 설정을 확인한다."""
    source = Path(source)
    selection = load_final_selection(source)
    data = read_json(source/'data_protocol.json')
    conditions = build_condition_table(data['settings']['history_seconds'], data['settings']['future_seconds'])
    if len(conditions) != 12:
        raise ValueError('기존 실험은 3자료×2관측×2예측의 12조건이어야 합니다.')
    for row in conditions.to_dict('records'):
        out = source/'experiments'/row['experiment']
        cfg, done = read_json(out/'config.json'), read_json(out/'complete.json')
        sig = fingerprint({k:v for k,v in cfg.items() if k != 'fingerprint'})
        if sig != cfg['fingerprint'] or sig != done['fingerprint']:
            raise ValueError(f"{row['experiment']}: 기존 설정·완료 기록 불일치")
        if cfg['condition'] != row or cfg['training'] != selection['training'] or cfg['architecture'] != selection['winner']['architecture']:
            raise ValueError('기존 12조건과 최종 선택 프로토콜이 다릅니다.')
        m = read_json(source/'prepared'/row['dataset']/'manifest.json')
        if cfg['prepared_fingerprint'] != m['fingerprint']:
            raise ValueError('학습 자료의 전처리 fingerprint가 다릅니다.')
        for name in ['best.pt', 'last.pt', 'history.csv']:
            if not (out/name).is_file():
                raise FileNotFoundError(f'{out/name}: 기존 전체 실행 결과를 복원하세요.')
    return selection, conditions


def audit_prepared(source, conditions):
    """3자료의 실제 분할·연속 시간·행동 정답·격자 ID를 전수 점검한다."""
    rows = []
    for key, spec in SPECS.items():
        folder = Path(source)/'prepared'/key
        with (folder/'tracks.pkl').open('rb') as f:
            tracks = pickle.load(f)
        ids = read_json(folder/'split_ids.json')
        sets = [set(map(int,ids[s])) for s in ['train','val','test']]
        assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]), '차량 분할 중첩'
        selected = set.union(*sets)
        assert len(selected) >= 100 and 0 not in selected
        for split, name, expected in zip(['train','val','test'], ['Train','Val','Test'], sets):
            a = np.load(folder/f'{name}Set_traj.npy')
            assert a.shape[1] == 47 and np.isfinite(a).all()
            assert set(a[:,1].astype(int)) == expected
            assert len(np.unique(a[:,[1,2]],axis=0)) == len(a), '중복 기준 시점'
            assert set(a[:,6].astype(int)) <= {1,2,3} and set(a[:,7].astype(int)) <= {1,2}
            assert all(int(i) == 0 or int(i) in tracks for i in np.unique(a[:,8:]))
            # 최대 과거 5초·미래 5초 및 라벨용 과거 4초를 같은 연속 구간에서 확인한다.
            for v in expected:
                tr = tracks[v]
                anchors = a[a[:,1] == v,2].astype(int)
                at = np.searchsorted(tr[:,0], anchors)
                lo, hi = at-6*spec['fps'], at+5*spec['fps']
                assert (lo >= 0).all() and (hi < len(tr)).all()
                assert np.array_equal(tr[at,0],anchors)
                missing = np.r_[0,np.cumsum(np.diff(tr[:,0]) != 1)]
                assert np.all(missing[hi] == missing[lo]), '필요 시간 구간 중 프레임 누락'
            # 기존 캐시의 라벨이 현재 수정된 정의와 같은지 확인한다. 저장 자료는 바꾸지 않는다.
            for r in a:
                tr = tracks[int(r[1])]
                i = int(np.searchsorted(tr[:,0],r[2]))
                assert tuple(r[6:8].astype(int)) == make_labels(tr,i,key), '저장 행동 라벨 불일치'
            lat = {str(int(k)):int(v) for k,v in zip(*np.unique(a[:,6],return_counts=True))}
            rows.append({'자료':key,'분할':split,'차량수':len(expected),'사례수':len(a),
                         '횡방향_라벨수':json.dumps(lat,ensure_ascii=False),
                         '최대_라벨_비율':max(lat.values())/len(a),'연속시간_검사':'통과'})
        del tracks
    return pd.DataFrame(rows)


def freeze_extension(source, target, main_epochs, purpose_horizons, purpose_reason):
    """학습 연장 전에 예산과 대표 예측시간을 고정한다. 새로운 독립 시험이라고 기록하지 않는다."""
    source, target = Path(source), Path(target)
    ensure_separate(source,target)
    if main_epochs != 50:
        raise ValueError('이번 보완본의 본학습은 50에폭으로 고정합니다.')
    if set(purpose_horizons) != {'highway','roundabout'} or any(v not in [3,5] for v in purpose_horizons.values()):
        raise ValueError('대표 미래 길이는 도로 유형별 3초 또는 5초를 지정하세요.')
    if len(purpose_reason.strip()) < 20:
        raise ValueError('대표 예측시간의 활용 목적을 20자 이상 기록하세요.')
    selection, conditions = load_baseline(source)
    settings = dict(selection['training'], main_epochs=main_epochs)
    if settings['pretrain_epochs'] != 5 or selection['training']['main_epochs'] != 20:
        raise ValueError('이 보완본은 기존 사전5＋본20 실험을 사전5＋본50으로 연장하는 전용입니다.')
    plan = {'source_directory':str(source.resolve()),'source_selection_fingerprint':selection['fingerprint'],
            'source_data_fingerprint':selection['data_fingerprint'],'architecture':selection['winner']['architecture'],
            'training':settings,'purpose_horizons':purpose_horizons,'purpose_reason':purpose_reason,
            'selection_policy':'도로별 고정 미래 길이에서 검증 NLL 순위, RMSE 순위, MAE 순위 순. 고속도로 두 자료 동일 가중.',
            'reason':'최소 50에폭 주석을 보수적으로 반영하고 기존 학습의 수렴 상태를 추가 확인한다.',
            'test_status':'기존 시험 결과를 이미 확인한 사후 보완. 독립 재현·새로운 일반화 증거 아님.',
            'source_configs':{r['experiment']:read_json(source/'experiments'/r['experiment']/'config.json')['fingerprint'] for r in conditions.to_dict('records')}}
    plan['fingerprint'] = fingerprint(plan)
    path = target/'extension_plan.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('이미 고정한 보완 계획과 다릅니다. 기존 계획을 덮어쓰지 마세요.')
    for name in ['results','feedback','experiments','decisions']:
        (target/name).mkdir(parents=True,exist_ok=True)
    json_write(path,plan)
    data = read_json(source/'data_protocol.json')
    if (target/'data_protocol.json').exists() and read_json(target/'data_protocol.json') != data:
        raise ValueError('보완 실행의 데이터 프로토콜이 다릅니다.')
    json_write(target/'data_protocol.json',data)
    return plan, conditions


def transplant_checkpoint(source, target, row, plan):
    """전체 상태를 검증한 뒤 별도 폴더로 이관한다. 원본 파일에는 쓰지 않는다."""
    old = Path(source)/'experiments'/row['experiment']
    new = Path(target)/'experiments'/row['experiment']
    cfg = experiment_config(row,plan['training'],plan['architecture'],target,data_root=source)
    sig = fingerprint(cfg)
    if new.exists():
        if not (new/'extension_origin.json').exists() or read_json(new/'config.json')['fingerprint'] != sig:
            raise ValueError(f'{new}: 출처 미확인 또는 다른 설정의 폴더입니다.')
        return
    oldcfg = read_json(old/'config.json')
    unchanged = dict(oldcfg['training'],main_epochs=plan['training']['main_epochs'])
    if unchanged != plan['training'] or oldcfg['architecture'] != plan['architecture']:
        raise ValueError('학습 길이 외의 설정 변경은 이 재개 방식으로 처리할 수 없습니다.')
    # 자신이 생성한 신뢰 가능한 checkpoint만 사용한다. 일반 공개 pickle은 열지 않는다.
    last = torch.load(old/'last.pt',map_location='cpu',weights_only=False)
    best = torch.load(old/'best.pt',map_location='cpu',weights_only=False)
    required = {'fingerprint','model','optimizer','epoch','history','best','best_epoch','torch_rng','python_rng','numpy_rng'}
    if not required <= set(last):
        raise ValueError('정확한 재개에 필요한 optimizer 또는 난수 상태가 누락됐습니다.')
    if last['fingerprint'] != oldcfg['fingerprint'] or best['fingerprint'] != oldcfg['fingerprint']:
        raise ValueError('원본 checkpoint fingerprint 불일치')
    if last['epoch'] != 24 or len(last['history']) != 25 or [int(x['epoch']) for x in last['history']] != list(range(1,26)):
        raise ValueError('기존 총 25에폭의 연속 학습 기록을 확인할 수 없습니다.')
    if last['best_epoch'] != best['epoch'] or not np.isclose(last['best'],best['validation_nll']):
        raise ValueError('기존 best와 last의 검증 최저 기록이 다릅니다.')
    scratch = new.with_name(new.name+'_이관중')
    if scratch.exists():
        raise RuntimeError(f'{scratch}에 중단된 이관 기록이 있습니다. 새 실행 폴더를 지정하세요.')
    scratch.mkdir(parents=True)
    last['fingerprint'] = sig
    best.update(fingerprint=sig,config=cfg)
    torch.save(last,scratch/'last.pt');torch.save(best,scratch/'best.pt')
    pd.DataFrame(last['history']).to_csv(scratch/'history.csv',index=False,encoding='utf-8-sig')
    json_write(scratch/'config.json',{'fingerprint':sig,**cfg})
    json_write(scratch/'extension_origin.json',{
        'source_config_fingerprint':oldcfg['fingerprint'],'target_config_fingerprint':sig,
        'source_last_sha256':file_sha256(old/'last.pt'),'source_best_sha256':file_sha256(old/'best.pt'),
        'source_best_nll':last['best'],'source_best_epoch':last['best_epoch'],
        'resumed_after_total_epochs':25,'only_change':'main_epochs:20→50',
        'note':'모델·optimizer·난수 상태·기존 best·25에폭 기록을 보존해 새 예산 fingerprint로 명시적으로 이관'})
    os.replace(scratch,new)


def run_extension(source,target,conditions,plan,max_jobs=1):
    if (Path(target)/'decisions'/'selection_locked.json').exists():
        raise RuntimeError('선정이 고정된 후에는 추가 학습하지 않습니다.')
    if not torch.cuda.is_available():
        raise RuntimeError('Colab 런타임을 T4 GPU로 바꾸고 01번부터 다시 실행하세요. CPU 장시간 실행은 시작하지 않습니다.')
    jobs = 0
    for row in conditions.to_dict('records'):
        out = Path(target)/'experiments'/row['experiment']
        if (out/'complete.json').exists():
            done = read_json(out/'complete.json')
            if done['completed_epochs'] != 55:
                raise ValueError('55에폭이 아닌 완료 기록 발견')
            continue
        if max_jobs is not None and jobs >= max_jobs:
            break
        transplant_checkpoint(source,target,row,plan)
        train_experiment(row,target,plan['training'],plan['architecture'],data_root=source)
        jobs += 1
    table = read_validation_table(target,conditions)
    table.to_csv(Path(target)/'results'/'validation_checkpoint_results.csv',index=False,encoding='utf-8-sig')
    print('최종 학습 완료:',len(table),'/12; 이번 실행:',jobs,'건. 미완료 조건은 같은 셀을 다시 실행하세요.')
    return table


def require_complete(target,conditions):
    rows = []
    for row in conditions.to_dict('records'):
        out = Path(target)/'experiments'/row['experiment']
        if not (out/'complete.json').exists():
            raise RuntimeError('12조건 학습을 모두 마쳐야 다음 단계로 진행할 수 있습니다.')
        cfg,done = read_json(out/'config.json'),read_json(out/'complete.json')
        if done['completed_epochs'] != 55 or done['fingerprint'] != cfg['fingerprint']:
            raise ValueError('완료 에폭 또는 설정 불일치')
        rows.append(row)
    return rows


def convergence_table(source,target,conditions):
    """수렴 여부를 임의 임계값으로 단정하지 않고 끝점·진동·최저 이후 변화를 보여준다."""
    rows=[]
    for row in conditions.to_dict('records'):
        exp=row['experiment'];out=Path(target)/'experiments'/exp
        if not (out/'history.csv').exists():continue
        h=pd.read_csv(out/'history.csv');m=h[h.phase=='main'];best=m.loc[m.val_loss.idxmin()];tail=m.tail(5)
        old=read_json(Path(source)/'experiments'/exp/'complete.json')
        message='최저 이후 종료: 안정적 수렴을 보증하지 않음'
        if int(best.epoch)>=int(h.epoch.max())-1:message='최저가 종료 직전: 추가 학습 여지 미확인'
        elif float(m.iloc[-1].val_loss)>float(best.val_loss):message='최저 이후 검증 악화: 과적합·변동 가능성'
        rows.append({'실험':exp,'완료_총에폭':int(h.epoch.max()),'기존_검증최저':old['validation_nll_feet'],
                     '보완_검증최저':float(best.val_loss),'최저_에폭':int(best.epoch),
                     '마지막_검증':float(m.iloc[-1].val_loss),'후반5_최소':float(tail.val_loss.min()),
                     '후반5_최대':float(tail.val_loss.max()),'해석':message})
    table=pd.DataFrame(rows)
    table.to_csv(Path(target)/'results'/'convergence_audit.csv',index=False,encoding='utf-8-sig')
    return table


def evaluate_validation(source,target,conditions,plan):
    require_complete(target,conditions)
    records=[]
    for row in conditions.to_dict('records'):
        r=evaluate_experiment(row,target,plan['architecture'],split='val',data_root=source)
        records.append(r)
    table=pd.DataFrame(records)
    table.to_csv(Path(target)/'results'/'validation_results.csv',index=False,encoding='utf-8-sig')
    return table


def lock_road_models(target,conditions,plan):
    """예측 길이는 계획에서 고정, 관측 길이만 검증으로 선택. 시험 표를 읽지 않는다."""
    require_complete(target,conditions)
    table=pd.read_csv(Path(target)/'results'/'validation_results.csv')
    if set(table.experiment) != set(conditions.experiment):raise ValueError('12조건 검증표가 필요합니다.')
    families=[];ranks=[]
    for family,keys in [('highway',['US101','I80']),('roundabout',['CitySim'])]:
        f=plan['purpose_horizons'][family]
        block=table[(table.dataset.isin(keys))&(table.future_seconds==f)].copy()
        for metric in ['NLL_feet','RMSE_m_course','MAE_m_course']:
            block[metric+'_rank']=block.groupby('dataset')[metric].rank(method='min')
        rank=block.groupby('history_seconds')[[m+'_rank' for m in ['NLL_feet','RMSE_m_course','MAE_m_course']]].mean().reset_index()
        rank=rank.sort_values(['NLL_feet_rank','RMSE_m_course_rank','MAE_m_course_rank','history_seconds'])
        h=int(rank.iloc[0].history_seconds)
        rank.insert(0,'도로유형',family);ranks.append(rank)
        families.append({'road_family':family,'history_seconds':h,'future_seconds':f,
                         'experiments':[f'{k}_H{h}_F{f}' for k in keys],
                         'weight_files':[f'experiments/{k}_H{h}_F{f}/best.pt' for k in keys],
                         'basis':'고정 예측시간 내 데이터별 검증 NLL 순위 동일가중; 동률 RMSE·MAE 순위',
                         'note':'두 도로 유형의 대표 설정. 고속도로 가중치는 US101/I80 각각이며 물리적 파일은 총3개.'})
    decision={'plan_fingerprint':plan['fingerprint'],'families':families,
              'test_use':'기존 시험을 이미 본 사후 보완이며 시험 결과로 선정하지 않음',
              'two_model_wording':'과제의 최종2개는 여기서 두 도로 유형의 대표 설정으로 제시. 가중치 정확히2개 요구 여부는 별도 확인 필요.'}
    path=Path(target)/'decisions'/'selection_locked.json'
    if path.exists() and read_json(path)!=decision:raise ValueError('기존 선정과 다릅니다. 시험 후 재선정하지 마세요.')
    json_write(path,decision)
    pd.concat(ranks,ignore_index=True).to_csv(Path(target)/'results'/'road_model_validation_ranks.csv',index=False,encoding='utf-8-sig')
    # 원래 프로토콜의 선택 출처를 보존하면서 연장 예산을 명시한다.
    selection=load_final_selection(plan['source_directory'])
    selection={k:v for k,v in selection.items() if k!='fingerprint'}
    selection['training']=plan['training'];selection['extension_plan_fingerprint']=plan['fingerprint']
    selection['selection_basis']='기존 검증 선택 R03 유지; 학습길이만50으로 보완. 기존 시험 개방 이력 유지.'
    selection['fingerprint']=fingerprint(selection)
    json_write(Path(target)/'final_protocol.json',selection)
    return pd.DataFrame([{'도로유형':x['road_family'],'과거초':x['history_seconds'],'미래초':x['future_seconds'],
                          '실제_모델':', '.join(x['experiments']),'선정근거':x['basis']} for x in families])


def evaluate_locked_test(source,target,conditions,plan):
    path=Path(target)/'decisions'/'selection_locked.json'
    if not path.exists() or read_json(path)['plan_fingerprint']!=plan['fingerprint']:
        raise RuntimeError('검증 기반 최종 대표 모형을 먼저 고정하세요.')
    require_complete(target,conditions)
    selection=load_final_selection(target)
    for row in conditions.to_dict('records'):
        cfg=read_json(Path(target)/'experiments'/row['experiment']/'config.json')
        if cfg['training']!=plan['training'] or cfg['architecture']!=plan['architecture']:
            raise ValueError('고정한 보완 계획과 다른 학습 설정입니다.')
        m=read_json(Path(source)/'prepared'/row['dataset']/'manifest.json')
        if cfg['prepared_fingerprint']!=m['fingerprint']:
            raise ValueError('기존 전처리와 다른 자료입니다.')
    marker={'selection_fingerprint':selection['fingerprint'],'test_use':'같은 시험자료의 사후 보완 보고. 새로운 독립 시험 아님.'}
    existing=Path(target)/'test_opened.json'
    if existing.exists() and read_json(existing)!=marker:
        raise ValueError('이미 시험을 개방한 다른 선정으로 바꿀 수 없습니다.')
    json_write(existing,marker)
    records=[]
    for row in conditions.to_dict('records'):
        r=evaluate_experiment(row,target,plan['architecture'],split='test',data_root=source)
        records.append(r)
        pd.DataFrame(records).to_csv(Path(target)/'results'/'test_results.csv',index=False,encoding='utf-8-sig')
        print(row['experiment'],'시험 보고용 평가 완료')
    json_write(Path(target)/'decisions'/'test_reuse_notice.json',{
        'status':'같은 시험자료의 사후 보완 결과. 새로운 독립 시험 아님.',
        'prohibited':'이 결과로 구조·학습률·예측시간·seed·분할을 다시 선택하지 않음'})
    return pd.DataFrame(records)


def same_time_comparisons(target,conditions):
    """미래 길이가 다른 모델을 같은 1·2·3초에서 비교하고 정답·사례가 같은지 확인한다."""
    rows=[]
    for key in SPECS:
        for h in sorted(conditions.history_seconds.unique()):
            exp3,exp5=f'{key}_H{h}_F3',f'{key}_H{h}_F5'
            a=Path(target)/'experiments'/exp3;b=Path(target)/'experiments'/exp5
            with np.load(a/'test_predictions.npz') as x,np.load(b/'test_predictions.npz') as y:
                assert np.array_equal(x['metadata'],y['metadata']), '미래 길이별 시험 사례가 다름'
                assert np.array_equal(x['actual_ft'],y['actual_ft'][:,:x['actual_ft'].shape[1]]), '공통 미래 정답 불일치'
            x=pd.read_csv(a/'test_metrics_by_time.csv');y=pd.read_csv(b/'test_metrics_by_time.csv')
            assert x['count'].nunique()==1 and y['count'].nunique()==1 and x['count'].iloc[0]==y['count'].iloc[0]
            for t in [1,2,3]:
                u=x[np.isclose(x.seconds,t)].iloc[0];v=y[np.isclose(y.seconds,t)].iloc[0]
                r={'자료':key,'과거초':int(h),'동일예측시점초':t,'사례수':int(u['count'])}
                for m in ['rmse_m','mae_m','nll_feet']:
                    r[f'F3_{m}']=float(u[m]);r[f'F5_{m}']=float(v[m]);r[f'F5-F3_{m}']=float(v[m]-u[m])
                rows.append(r)
    result=pd.DataFrame(rows)
    result.to_csv(Path(target)/'results'/'same_time_future_comparison.csv',index=False,encoding='utf-8-sig')
    # 같은 예측 길이에서 과거3/5도 같은 차량·시점의 사례인지 확인한다.
    history=[]
    for key in SPECS:
        for f in [3,5]:
            a=Path(target)/'experiments'/f'{key}_H3_F{f}';b=Path(target)/'experiments'/f'{key}_H5_F{f}'
            with np.load(a/'test_predictions.npz') as x,np.load(b/'test_predictions.npz') as y:
                assert np.array_equal(x['metadata'],y['metadata']) and np.array_equal(x['actual_ft'],y['actual_ft'])
            x=pd.read_csv(a/'test_metrics_by_time.csv');y=pd.read_csv(b/'test_metrics_by_time.csv')
            for t in range(1,f+1):
                u=x[np.isclose(x.seconds,t)].iloc[0];v=y[np.isclose(y.seconds,t)].iloc[0]
                history.append({'자료':key,'미래초':f,'시점초':t,'H3_RMSE_m':u.rmse_m,'H5_RMSE_m':v.rmse_m,
                                'H5-H3_RMSE_m':v.rmse_m-u.rmse_m})
    pd.DataFrame(history).to_csv(Path(target)/'results'/'same_time_history_comparison.csv',index=False,encoding='utf-8-sig')
    return result


def export_supplement(source,target,conditions,plan):
    """결과를 만들지 않고 실제 생성된 CSV·PNG·기록만 전달용 ZIP에 담는다."""
    target=Path(target)
    notice={
        'epoch_policy':'사전5＋본50=총55. 기존25의 전체 상태에서30에폭 연장.',
        'model_scope':'기존 R03·분할·라벨·격자·학습률·배치·seed 유지. 전처리 재선정·재탐색 없음.',
        'time_scope':'NGSIM 10Hz/2=0.2초, CitySim30Hz/3=0.1초. 같은 시점 비교는1·2·3초.',
        'limitations':['최종12조건은 단일seed42. 탐색의2seed와 구분.',
                       '학습 연장·대표모형 설명은 기존 시험 결과를 확인한 뒤의 사후 보완.',
                       'CitySim 라벨 희소성·곡선 직선변위·부호 없는 거리격자 한계 유지.',
                       '차량분할은 장면·주변차량까지 독립인 분할이 아님.',
                       '예측시간의 대표 선택은 안전제어 가능성을 입증하지 않음.',
                       'TTC·PET·사고율·확률보정·실시간성·특성 제거 실험은 미수행.',
                       '두 도로유형 대표 설정과 실제3개 가중치를 구분. 강의 최종2개 문구 해석 여지 남음.'],
        'submission':'과제①30%·과제②30%·구성40%. 예측모형문헌5편, 두 과제 방법·결과, 활용결론과 별도 개인·팀 제출물을 확인.'}
    json_write(target/'feedback'/'보완_해석범위.json',notice)
    files=[]
    for folder in ['results','decisions','feedback']:
        files += [p for p in (target/folder).rglob('*') if p.is_file()]
    files += [p for p in [target/'extension_plan.json',target/'final_protocol.json'] if p.exists()]
    files += list((target/'experiments').glob('*/history.csv'))
    files += list((target/'experiments').glob('*/*.png'))
    files += list((target/'experiments').glob('*/test_metrics_by_time.csv'))
    files += list((target/'experiments').glob('*/val_metrics_by_time.csv'))
    zip_path=target/'보완실행_공유결과.zip'
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):z.write(p,p.relative_to(target))
    print('공유할 파일:',zip_path)
    print('원본·가중치는 포함하지 않았습니다. 기존/보완 결과 폴더는 Drive에 함께 보관하세요.')
    return zip_path
