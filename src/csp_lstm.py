"""완료 노트북의 공통 정의만 추출한 모듈. 사용 예시는 노트북을 참조하세요."""

# ── 코드 셀 설명 ──
# 원본 읽기·입력 검증·파일 저장에 사용할 공통 함수를 정의한다.
# 정의 셀 자체는 데이터를 전처리하거나 모델을 학습하지 않는다.

"""5조 PBL② 실행 코드. 실습7·8 및 Deo & Trivedi(2018) 구조를 기반으로 정리.
노트북에도 같은 코드를 포함하므로 이 파일을 따로 업로드할 필요는 없습니다.
"""
from pathlib import Path
import os, sys, json, hashlib, pickle, random, time, math, platform, warnings
import numpy as np
import pandas as pd

VERSION = 'team5-csp-v2.0'
FT_TO_M = 0.3048
SPECS = {
 'US101': {'file':'trajectories-0805am-0820am.txt','fps':10,'ds':2,'kind':'highway','dataset_id':1},
 'I80': {'file':'trajectories-0500-0515.txt','fps':10,'ds':2,'kind':'highway','dataset_id':2},
 'CitySim': {'file':'RoundaboutA-01.csv','fps':30,'ds':3,'kind':'roundabout','dataset_id':5},
}
BASE_COLUMNS = ['dataset_id','vehicle_id','frame','lane','x_ft','y_ft']
FEATURE_COLUMNS = BASE_COLUMNS + ['lateral_label','longitudinal_label'] + [f'grid_{i:02d}' for i in range(39)]


# 임시 파일에 기록한 뒤 교체해 저장 중단으로 기존 JSON이 깨지는 위험을 줄인다.
def json_write(path, obj):
    """중간에 쓰기가 끊겨도 기존 JSON이 깨지지 않도록 임시 파일 후 교체."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    os.replace(tmp,path)


# 조건 묶음을 일정한 순서로 직렬화해 변경 여부를 비교하는 해시를 만든다.
def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()


# 파일 전체 바이트를 나눠 읽어 같은 이름의 다른 원본도 구분한다.
def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


# 배정된 정확한 파일명이 하나만 발견되는지 확인한다. 없거나 중복이면 중단한다.
def locate_sources(root):
    """지정한 폴더 안에서 정확한 배정 파일명만 찾음. 중복이면 임의 선택하지 않음."""
    root=Path(root)
    if not root.is_dir():raise FileNotFoundError(f'데이터 폴더가 없습니다: {root}')
    found={}
    for key,spec in SPECS.items():
        hits=list(root.rglob(spec['file']))
        if len(hits)!=1:raise ValueError(f'{key}: 파일 {len(hits)}개 발견. DATA_ROOT를 정확한 데이터 폴더로 지정하세요: {hits}')
        found[key]=hits[0]
    return found


# 필수 열·단위·정수 ID·중복을 검사하고 모든 차량을 공통 열 구조로 변환한다.
def read_source(path,key):
    """메모리 절약을 위해 필요한 원본 열만 로딩. ID/프레임은 정수로 유지."""
    spec=SPECS[key];path=Path(path)
    if key=='CitySim':
        cols=['carId','frameNum','laneId','carCenterX','carCenterXft','carCenterYft','speed']
        raw=pd.read_csv(path,usecols=cols)
        original_rows=len(raw);original_vehicles=int(raw.carId.nunique())
        # 실습7의 분석 영역과 Y축 변환 유지. 픽셀 값은 영역 선택에만 사용.
        raw=raw.loc[raw.carCenterX>1002].copy()
        df=raw.rename(columns={'carId':'original_id','frameNum':'frame','laneId':'lane','carCenterXft':'x_ft','carCenterYft':'y_ft'})
        df['y_ft']=-df['y_ft']
        df=df[['original_id','frame','lane','x_ft','y_ft']]
    else:
        # 원본 0:id 1:frame 4:Local_X 5:Local_Y 13:Lane_ID (0 기반)
        raw=pd.read_csv(path,sep=r'\s+',header=None,usecols=[0,1,4,5,13])
        original_rows=len(raw);original_vehicles=int(raw[0].nunique())
        df=raw.rename(columns={0:'original_id',1:'frame',4:'x_ft',5:'y_ft',13:'lane'})
        df=df[['original_id','frame','lane','x_ft','y_ft']].copy()
        if key=='US101':df['lane']=np.minimum(df['lane'],6)
        # I-80에는 US-101의 6차로 통합을 적용하지 않음.
    if not np.isfinite(df.to_numpy(dtype=np.float64)).all():
        raise ValueError(f'{key}: 필수 열에 결측/무한대가 있습니다. 임의 삭제 대신 원인을 먼저 확인하세요.')
    for col in ['original_id','frame','lane']:
        if not np.array_equal(df[col].to_numpy(),np.rint(df[col].to_numpy())):
            raise ValueError(f'{key}: {col}에 정수가 아닌 값 존재')
        df[col]=df[col].astype(np.int64)
    n_before=len(df);df=df.drop_duplicates()
    removed=n_before-len(df)
    if df.duplicated(['original_id','frame']).any():
        bad=df.loc[df.duplicated(['original_id','frame'],keep=False)].head(10)
        raise ValueError(f'{key}: 같은 차량·프레임의 서로 다른 기록이 있습니다.\n{bad}')
    # CitySim의 실제 ID 0과 빈 그리드 0이 충돌하지 않도록 모든 데이터에 양수 ID 매핑.
    ids=np.sort(df.original_id.unique())
    mapping=pd.DataFrame({'original_id':ids,'vehicle_id':np.arange(1,len(ids)+1)})
    id_map=dict(zip(mapping.original_id,mapping.vehicle_id))
    df['vehicle_id']=df.original_id.map(id_map).astype(np.int64)
    df['dataset_id']=spec['dataset_id']
    df=df.sort_values(['vehicle_id','frame']).reset_index(drop=True)
    quality={'dataset':key,'original_rows':original_rows,'original_vehicles':original_vehicles,
       'after_region_rows':n_before,'identical_duplicate_rows_removed':removed,
       'usable_rows':len(df),'usable_vehicles':len(ids),'required_fields_nan':0,
       'fps':spec['fps'],'coordinates':'feet; CitySim y sign flipped',
       'lane_values':sorted(int(x) for x in df.lane.unique())}
    return df,mapping,quality


# 차량별 시간 순서 궤적을 만든다. 주변 차량은 선정 Ego 외에도 보존한다.
def create_tracks(df):
    """원본 전체 차량을 보존. 각 궤적은 [frame,lane,x,y]."""
    return {int(k):g[['frame','lane','x_ft','y_ft']].to_numpy(dtype=np.float64)
            for k,g in df.groupby('vehicle_id',sort=True)}

# ── 코드 셀 설명 ──
# 연속 프레임, 행동 라벨, 주변 차량 격자와 차량별 분할을 만드는 함수를 정의한다.
# CitySim 진입·진출 구분은 원본 이동 방향 점검 후 수정한 매핑을 사용한다.
# 기존 캐시 재사용 시 현재 매핑과 저장 라벨·격자가 일치하는지도 검사한다.

# 프레임이 빠진 곳에서 궤적을 나눠 누락 구간을 가로지르는 사례를 방지한다.
def contiguous_bounds(track):
    """차량 궤적의 프레임 누락을 건너뛰어 연속 구간을 판별."""
    breaks=np.flatnonzero(np.diff(track[:,0])!=1)+1

    starts=np.r_[0,breaks];ends=np.r_[breaks,len(track)]
    return [(int(a),int(b)) for a,b in zip(starts,ends)]


# 과거·미래가 완전히 존재하는 연속 구간에서 공통 예측 시작점을 고른다.
def valid_anchor_indices(track,fps,history_sec=6,future_sec=5,stride_sec=1.0):
    """최대 조건에 맞는 공통 anchor. 실제 프레임 연속성 및 완전한 미래 구간 보장."""
    step=round(fps*stride_sec)
    if step<1 or not np.isclose(step,fps*stride_sec):raise ValueError('anchor 간격이 원본 프레임의 정수 배수가 아닙니다.')
    anchors=[]
    for start,end in contiguous_bounds(track):
        lo=start+round(history_sec*fps);hi=end-round(future_sec*fps)
        if hi>lo:
            candidates=np.arange(lo,hi)
            anchors.extend(candidates[track[candidates,0].astype(np.int64)%step==0].tolist())
    return np.asarray(anchors,dtype=np.int64)


# CitySim 차로0은회전, 1·6·8·10은진입, 5·7·9·11은진출로 구분한다.
def lane_type(lane):
    """실제 이동 방향에 맞춰 진입·회전·진출을 구분한다."""
    lane = int(lane)

    if lane == 0:
        return 'roundabout'
    if lane in [1, 6, 8, 10]:
        return 'entry'
    if lane in [5, 7, 9, 11]:
        return 'exit'

    raise ValueError(f'확인이 필요한 차로 ID: {lane}')


# 과거·미래의 움직임으로 학습 정답 행동을 만든다. 미래 라벨은 시험 예측 입력이 아니다.
def make_labels(track,i,key):
    """실습의 ±4초 차로·과거3초/미래5초 속도비 라벨. 미래는 학습 정답 라벨로만 사용."""
    fps=SPECS[key]['fps'];cur=track[i];past=track[i-4*fps];future=track[i+4*fps]
    if key=='CitySim':
        # 실습7의 클래스 부호를 그대로 유지 (회전차로의 진출 전후가 모두 3일 수도 있음).
        c,p,f=lane_type(cur[1]),lane_type(past[1]),lane_type(future[1])
        if c=='roundabout':lat=3 if p=='entry' or f=='exit' else 1
        elif c=='entry':lat=3 if f=='roundabout' else 1
        else:lat=2 if p=='roundabout' else 1
        past_dis=np.linalg.norm(cur[2:4]-track[i-3*fps,2:4])
        future_dis=np.linalg.norm(track[i+5*fps,2:4]-cur[2:4])
    else:
        if future[1]>cur[1] or cur[1]>past[1]:lat=3
        elif future[1]<cur[1] or cur[1]<past[1]:lat=2
        else:lat=1
        past_dis=cur[3]-track[i-3*fps,3]
        future_dis=track[i+5*fps,3]-cur[3]
    # 인덱스 수 대신 실제 초를 사용. 끝점을 정확히 3초/5초로 맞춤.
    vh=past_dis/3.0;vf=future_dis/5.0
    lon=2 if vh>0 and vf/vh<0.8 else 1
    return lat,lon


# 현재 시점 주변 차량을39칸에 배치한다. 같은 칸 충돌과 거리 표현 한계가 있다.
def grid_neighbors(frame,ego,key):
    """실습의 13×3,15ft,90ft 격자 유지. 여러 차량이 같은 칸이면 ID순 마지막 차량."""
    grid=np.zeros(39,dtype=np.int64);collisions=0
    if key=='CitySim':
        et=lane_type(ego[3]);lanes=frame[:,3];other=frame[:,1]!=ego[1]
        if et=='roundabout':allowed=[np.zeros(len(frame),bool),lanes==0,np.zeros(len(frame),bool)]
        elif et=='entry':allowed=[np.zeros(len(frame),bool),lanes==ego[3],lanes==0]
        else:allowed=[lanes==0,lanes==ego[3],np.zeros(len(frame),bool)]
        dist=np.linalg.norm(frame[:,4:6]-ego[4:6],axis=1)
        # 실습의 부호 없는 유클리드 거리 방식 유지. 회전 방향/곡선 길이 기반 그리드는 추가분석 대상.
        for row,allowed_mask in enumerate(allowed):
            for pos in np.flatnonzero(allowed_mask&other&(dist<90)&(dist>0)):
                cell=row*13+min(max(round((dist[pos]+90)/15),0),12)
                collisions+=int(grid[cell]!=0);grid[cell]=int(frame[pos,1])
    else:
        relative_y=frame[:,5]-ego[5]
        for pos in range(len(frame)):
            if frame[pos,1]==ego[1] or abs(relative_y[pos])>=90:continue
            delta=int(frame[pos,3]-ego[3])
            if delta not in [-1,0,1]:continue
            # 왼쪽 0,현재13,오른쪽26. 원 실습의 왼쪽 +1 오프셋을 0으로 정합.
            row=delta+1;cell=row*13+int(round((relative_y[pos]+90)/15))
            if row*13<=cell<(row+1)*13:
                collisions+=int(grid[cell]!=0);grid[cell]=int(frame[pos,1])
    return grid,collisions


# 저장한 전체 라벨·격자가 현재 매핑으로 다시 계산한 값과 일치하는지 검사한다.
def verify_citysim_cache(path, folder):
    """현재 진입·진출 매핑과 저장된 라벨·격자를 비교한다. 기존 결과는 수정하지 않는다."""
    folder = Path(folder)
    with (folder/'tracks.pkl').open('rb') as fh:
        tracks = pickle.load(fh)
    arrays = [np.load(folder/f'{name}Set_traj.npy') for name in ['Train','Val','Test']]
    mapping = {str(lane):lane_type(lane) for lane in [0,1,5,6,7,8,9,10,11]}
    signature = {'mapping':mapping,
                 'files':{f'{name}Set_traj.npy':file_sha256(folder/f'{name}Set_traj.npy')
                          for name in ['Train','Val','Test']},
                 'tracks_sha256':file_sha256(folder/'tracks.pkl'),
                 'source_sha256':file_sha256(path)}
    marker = folder/'citysim_mapping_audit.json'
    if marker.exists():
        previous = json.loads(marker.read_text(encoding='utf-8'))
        if previous.get('signature') == signature:
            return
    df, _, _ = read_source(path, 'CitySim')
    frames = {int(f):g[BASE_COLUMNS].to_numpy(dtype=np.float64)
              for f,g in df.groupby('frame',sort=False)}
    checked = 0
    for rows in arrays:
        for row in rows:
            track = tracks[int(row[1])]
            index = int(np.searchsorted(track[:,0], row[2]))
            if index >= len(track) or track[index,0] != row[2]:
                raise ValueError('CitySim 저장 자료의 차량·시점 불일치')
            expected_labels = np.asarray(make_labels(track,index,'CitySim'))
            ego = row.astype(np.float64).copy()
            ego[4:6] = track[index,2:4]
            expected_grid, _ = grid_neighbors(frames[int(row[2])],ego,'CitySim')
            if not np.array_equal(row[6:8],expected_labels):
                raise ValueError('CitySim 저장 라벨과 현재 매핑이 다릅니다. 기존 결과를 덮어쓰지 말고 전처리 이력을 확인하세요.')
            if not np.array_equal(row[8:],expected_grid):
                raise ValueError('CitySim 저장 격자와 현재 매핑이 다릅니다. 기존 결과를 덮어쓰지 말고 전처리 이력을 확인하세요.')
            checked += 1
    json_write(marker, {'signature':signature,'checked_anchors':checked,
                        'status':'현재 매핑의 라벨·격자와 저장 자료 일치'})


# 원본 검증→연속 사례 생성→차량 선정·분할→라벨·격자→배열·기록 저장 순서로 처리한다.
def prepare_dataset(path,key,root,settings):
    """입력 검증→전체 주변 차량 보존→Ego 선정→차량 기준 분할→47열/딕셔너리 저장."""
    spec=SPECS[key];out=Path(root)/'prepared'/key;out.mkdir(parents=True,exist_ok=True)
    source={'name':Path(path).name,'bytes':Path(path).stat().st_size,'sha256':file_sha256(path)}
    protocol={'version':VERSION,'source':source,'dataset':key,'settings':settings,'spec':spec}
    sig=fingerprint(protocol);marker=out/'manifest.json'
    if marker.exists():
        previous=json.loads(marker.read_text(encoding='utf-8'))
        if previous['fingerprint']!=sig:raise ValueError(f'{key}: 기존 전처리 설정과 다릅니다. RUN_NAME을 바꿔 별도로 실행하세요.')
        if all((out/n).is_file() for n in ['tracks.pkl','TrainSet_traj.npy','ValSet_traj.npy','TestSet_traj.npy','split_ids.json','ego_summary.csv']):
            if key == 'CitySim':
                verify_citysim_cache(path,out)
            print(f'{key}: 저장 전처리 재사용');return previous
    df,mapping,quality=read_source(path,key);mapping.to_csv(out/'vehicle_id_mapping.csv',index=False,encoding='utf-8-sig')
    tracks=create_tracks(df)
    anchors={k:valid_anchor_indices(v,spec['fps'],max(settings.get('history_floor_seconds',6),max(settings.get('history_seconds',[3,5]))),max(5,max(settings['future_seconds'])),settings['anchor_stride_seconds']) for k,v in tracks.items()}
    eligible=np.array([k for k,v in anchors.items() if len(v)>0],dtype=np.int64)
    n=settings['n_ego']
    if n<100:raise ValueError('본 실험은 데이터별 Ego 최소100대가 필요합니다.')
    if len(eligible)<n:raise ValueError(f'{key}: 유효 Ego {len(eligible)}대뿐입니다. N_EGO={n}를 100 이상 범위에서 조정하세요.')
    # 같은 seed에서 선정 차량을 고정한다. 후보 차량 수를 늘리면 앞선 선정 집합을 포함한다.
    selected=np.sort(np.random.default_rng(settings['seed']).permutation(eligible)[:n])
    # 차량 선정과 별도 난수 흐름으로 분할한다. 기본 seed42이므로 실제 분할 seed는43이다.
    shuffled=np.random.default_rng(settings['seed']+1).permutation(selected)
    nt=int(n*0.7);nv=int(n*0.1)
    split={'train':shuffled[:nt].tolist(),'val':shuffled[nt:nt+nv].tolist(),'test':shuffled[nt+nv:].tolist()}
    assert not(set(split['train'])&set(split['val']) or set(split['train'])&set(split['test']) or set(split['val'])&set(split['test']))
    # 프레임별 전체 차량 사전: Ego만으로 주변 차량을 탐색하지 않음.
    frame_map={int(f):g[BASE_COLUMNS].to_numpy(dtype=np.float64) for f,g in df.groupby('frame',sort=False)}
    rows=[];summary=[];collisions=0
    for count,vid in enumerate(selected):
        tr=tracks[int(vid)];idxs=anchors[int(vid)];speeds=[];lat_values=[]
        for i in idxs:
            a=np.zeros(47,dtype=np.float64);a[:6]=[spec['dataset_id'],vid,tr[i,0],tr[i,1],tr[i,2],tr[i,3]]
            a[6:8]=make_labels(tr,int(i),key);a[8:],cl=grid_neighbors(frame_map[int(a[2])],a,key);collisions+=cl;rows.append(a);lat_values.append(a[6])
            speeds.append(np.linalg.norm(tr[i,2:4]-tr[i-spec['fps'],2:4])*FT_TO_M)
        original=int(mapping.loc[mapping.vehicle_id==vid,'original_id'].iloc[0])
        summary.append({'dataset':key,'vehicle_id':int(vid),'original_id':original,'anchors':len(idxs),'mean_speed_mps':float(np.mean(speeds)),'nonkeep_anchor_fraction':float(np.mean(np.asarray(lat_values)!=1))})
        if (count+1)%50==0:print(f'{key}: Ego {count+1}/{n}',flush=True)
    features=np.asarray(rows,dtype=np.float32)
    if not np.isfinite(features).all():raise ValueError('전처리 배열에 비정상 값')
    if len(np.unique(features[:,1]))!=n:raise AssertionError('선정 Ego 수 불일치')
    with (out/'tracks.pkl').open('wb') as f:pickle.dump(tracks,f,protocol=pickle.HIGHEST_PROTOCOL)
    for label,name in [('train','TrainSet'),('val','ValSet'),('test','TestSet')]:
        arr=features[np.isin(features[:,1],split[label])]
        if len(arr)==0:raise ValueError(f'{key} {label}: 빈 데이터')
        np.save(out/f'{name}_traj.npy',arr)
    json_write(out/'split_ids.json',split)
    pd.DataFrame(summary).to_csv(out/'ego_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame({'index':np.arange(47),'feature':FEATURE_COLUMNS}).to_csv(out/'feature_dictionary.csv',index=False,encoding='utf-8-sig')
    quality.update({'eligible_ego':len(eligible),'selected_ego':n,'anchors_total':len(features),'grid_cell_overwrites':collisions,
        'class_counts_lateral':pd.Series(features[:,6].astype(int)).value_counts().sort_index().to_dict(),
        'class_counts_longitudinal':pd.Series(features[:,7].astype(int)).value_counts().sort_index().to_dict()})
    result={'fingerprint':sig,'protocol':protocol,'quality':quality,'split':{k:{'vehicles':len(v),'anchors':int(np.isin(features[:,1],v).sum())} for k,v in split.items()},'files_complete':True}
    json_write(marker,result);return result


# 전처리 결과를 읽어 분포와 고정 규칙으로 고른 궤적을 그린다.
def plot_preparation(root,key):
    import matplotlib.pyplot as plt
    folder=Path(root)/'prepared'/key;summary=pd.read_csv(folder/'ego_summary.csv')
    arr=np.concatenate([np.load(folder/f'{x}Set_traj.npy') for x in ['Train','Val','Test']])
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    axes[0].hist(summary.mean_speed_mps,bins=20);axes[0].set(xlabel='Ego mean speed (m/s)',ylabel='Vehicles',title=f'{key}: vehicle-level speed')
    axes[1].bar(*np.unique(arr[:,6],return_counts=True));axes[1].set(xlabel='Course lateral label',ylabel='Anchors',title='Maneuver distribution')
    groups=[arr[arr[:,1]==v] for v in summary.vehicle_id.head(8)]
    for g in groups:axes[2].plot(g[:,4]*FT_TO_M,g[:,5]*FT_TO_M,alpha=.7)
    axes[2].set(xlabel='x (m)',ylabel='y (m)',title='Example tracks (8 selected Ego)');axes[2].set_aspect('equal',adjustable='datalim')
    fig.tight_layout();fig.savefig(folder/'eda.png',dpi=160,bbox_inches='tight');plt.show()


# 초를 원본 프레임과 다운샘플 시점 수로 변환해12개 실험 조건을 만든다.
def build_condition_table(history_seconds=(3,5),future_seconds=(3,5)):
    rows=[]
    for key,spec in SPECS.items():
        for h in history_seconds:
            for f in future_seconds:
                if h<=0 or f<=0 or (h*spec['fps'])%spec['ds'] or (f*spec['fps'])%spec['ds']:
                    raise ValueError('길이는 양수이며 다운샘플 후 정수 시점 수가 되어야 합니다.')
                rows.append({'experiment':f'{key}_H{h}_F{f}','dataset':key,'history_seconds':h,'future_seconds':f,
                    'fps':spec['fps'],'downsample':spec['ds'],'dt_seconds':spec['ds']/spec['fps'],
                    't_h':h*spec['fps'],'t_f':f*spec['fps'],
                    'in_length':h*spec['fps']//spec['ds']+1,'out_length':f*spec['fps']//spec['ds']})
    return pd.DataFrame(rows)

# ── 코드 셀 설명 ──
# 근거표와 단계별 탐색·선택 규칙을 정의한다.
# 데이터 조건은 표본수·라벨분포·계산량으로 정하고, 모델 후보는 검증 점수로 비교한다.
# 시험 결과를 이미 확인한 실행에서는 재탐색을 막는다.

"""검증 자료만 사용하는 단계별 탐색. 이 모듈은 노트북 안에도 포함됩니다."""
import itertools

SOURCE_TABLE = [
 {'항목':'모델 계열·격자·행동 클래스','구분':'고정','후보':'CSP-LSTM / 13×3 / 횡3·종2','근거':'실습7·8 및 Deo2018 구조','출처':'https://github.com/nachiket92/conv-social-pooling/blob/master/model.py','판단':'과제 구조 유지. 탐색하지 않음'},
 {'항목':'관측·예측 길이','구분':'과제 실험 요인','후보':'과거 3·5초 × 미래 3·5초','근거':'원논문 코드의 3초 관측·5초 예측을 중심으로 비교 조건 구성. 3/5 선택 자체는 우리 설계','출처':'https://github.com/nachiket92/conv-social-pooling/blob/master/utils.py','판단':'미래를 짧게 해 오차가 작아졌다고 최적모델 선정하지 않음'},
 {'항목':'원본FPS·다운샘플','구분':'고정','후보':'NGSIM 10/2, CitySim 30/3','근거':'실습 노트북의 데이터별 시간 기준','출처':'실습7·8 Dataset 및 학습 셀','판단':'초 단위로 환산하고 비교 표에 dt 표기'},
 {'항목':'Ego 수','구분':'데이터 진단 후 확정','후보':'100 / 200 / 300','근거':'과제 최소100대 + 현재 파일의 유효 차량 확보량. 200·300은 우리 계산 예산 후보','출처':'Practice study8 p44–45; 실제 데이터 진단','판단':'포함 차량·행동 분포·계산량 비교. 시험 오차로 차량 수 선택 금지'},
 {'항목':'anchor 간격','구분':'데이터 진단 후 확정','후보':'0.5 / 1초','근거':'겹친 시나리오·계산량을 줄이기 위한 우리 후보','출처':'실제 데이터별 시나리오 수·중첩 진단','판단':'실측 시나리오 수로 선택. 독립성 확보 주장 금지'},
 {'항목':'최소 과거 확보','구분':'데이터 진단 후 확정','후보':'5 / 6초','근거':'최대 입력5초 확보 vs 실습6초 필터. 라벨 과거4초도 확보','출처':'실습7 전처리·실습8 p29','판단':'행동 라벨 소실·유효 차량 수 확인 후 확정'},
 {'항목':'차량 분할','구분':'고정','후보':'70 / 10 / 20%','근거':'실습 기준을 실제 차량 목록에 적용','출처':'실습8 p27; 실습7 p23','판단':'선정 seed42·분할 seed43 고정. 분할비를 점수 보고 최적화하지 않음'},
 {'항목':'용량 profile','구분':'1차 탐색','후보':'paper / course','근거':'paper: enc64/emb32/CNN64·16, course: enc128/emb64/CNN128·32','출처':'https://github.com/nachiket92/conv-social-pooling/blob/master/train.py','판단':'논문·실습 범위의 묶음 비교. 여러 용량이 함께 변하므로 한 파라미터의 인과효과 주장 금지'},
 {'항목':'학습률','구분':'1차→2차 탐색','후보':'1차 0.0003 / 0.001 / 0.003; 2차 선별값×0.5/1/2','근거':'원논문 Adam0.001 주변을 우리가 정한 배율로 탐색','출처':'Deo2018 §4.4; 원코드 train.py','판단':'이 범위 전체가 논문 권장값이라는 뜻은 아님'},
 {'항목':'dropout','구분':'1차 탐색','후보':'0 / 0.1 / 0.3','근거':'원코드 dropout없음(0), 실습 RoundNet0.3, 중간0.1은 우리 보간 후보','출처':'원코드 model.py; 실습7 RoundNet','판단':'정규화 강도 후보. 높은 값이 항상 좋은 것은 아님'},
 {'항목':'batch','구분':'1차 탐색','후보':'32 / 64 / 128','근거':'실습 CitySim32·NGSIM/원코드128, 중간64는 우리 후보','출처':'실습7·8 학습 셀; 원코드 train.py','판단':'메모리·시간·검증 점수 함께 기록'},
 {'항목':'epoch','구분':'예산 단계','후보':'사전5+본5 → 사전5+본20','근거':'MSE→NLL 원 학습단계 유지. 5→20은 계산 예산별 우리 비교 설계','출처':'원코드 train.py; Hyperband(개념 참고)','판단':'단계 내 동일 예산. 짧은 선별 결과를 최종 성능으로 발표하지 않음'},
 {'항목':'반복 seed','구분':'2차 반복','후보':'42 / 123','근거':'초기화·배치순서 변동 확인을 위한 고정 두 seed','출처':'우리 재현성 설계','판단':'분할은 고정. 2회는 안정성의 거친 점검이며 유의성 증명 아님'},
 {'항목':'후보 탐색 방식','구분':'검증 기반 선택','후보':'1차 기준2+무작위2 → 2차 주변 후보3×seed2','근거':'작은 예산에서 무작위 탐색 및 단계적 예산 배분 개념 참고','출처':'https://www.jmlr.org/papers/v13/bergstra12a.html ; https://www.jmlr.org/papers/v18/16-558.html','판단':'Hyperband/Optuna 구현이라고 부르지 않음. 제한 탐색이며 전역 최적 보장 없음'},
 {'항목':'선택 기준','구분':'사전 고정','후보':'데이터별 검증 NLL순위 평균 → RMSE순위 → MAE순위 → 파라미터 수','근거':'확률 예측 목적과 도로별 점수 규모 차이 고려한 우리 결정 규칙','출처':'실습 NLL평가 + 우리 균등가중 설계','판단':'NLL이 음수일 수 있어 NLL 비율 금지. 전체 시험 자료는 선택 후 한 번 개방'},
]
SOURCE_TABLE.extend([
 {'항목':'좌표·정규화','구분':'고정','후보':'feet 상대좌표 학습 / MAE·RMSE만 m 변환','근거':'실습 좌표 정의·NLL 밀도 단위 유지','출처':'실습7 carCenterXft/Yft; 실습8 NGSIM Local_X/Y','판단':'전처리 스케일을 바꿔 NLL이 낮아졌다고 성능 향상 주장 금지'},
 {'항목':'행동 라벨 규칙','구분':'고정·정의 검토','후보':'차로 ±4초, 속도 과거3초/미래5초, 감속비0.8','근거':'실습 운전행동 정의','출처':'실습7 전처리; 실습8 p23–24','판단':'라벨 정의를 오차가 작게 나오도록 튜닝하지 않음. CitySim 분포 불균형 원인 확인'},
 {'항목':'gradient clipping','구분':'고정','후보':'norm10','근거':'원 저자 train.py 안정화 설정','출처':'https://github.com/nachiket92/conv-social-pooling/blob/master/train.py','판단':'발산 방지. 후보마다 바꾸지 않음'},
 {'항목':'확률 출력 수치 보호','구분':'고정','후보':'log inverse-std -7~7, correlation -0.999~0.999','근거':'exp overflow·완전상관 분모0 방지용 구현 범위','출처':'이변량Gaussian 수식에 따른 우리 수치 안정화','판단':'논문 최적값 아님. 수치 실패 건수도 기록'},
 {'항목':'가중치 초기화','구분':'고정','후보':'PyTorch 기본 초기화','근거':'공통 클래스에서 모든 profile에 동일한 초기화 규칙','출처':'현재 구현 SocialPoolingLSTM','판단':'CitySim 원 실습의 별도 Xavier 초기화와 다름을 기록'},
])

PROFILES = {
 'paper':{'encoder_size':64,'decoder_size':128,'input_embedding_size':32,'dyn_embedding_size':32,'soc_conv_depth':64,'conv_3x1_depth':16},
 'course':{'encoder_size':128,'decoder_size':128,'input_embedding_size':64,'dyn_embedding_size':64,'soc_conv_depth':128,'conv_3x1_depth':32},
}


# 시험 자료를 이미 개방한 실행에서 데이터 변경·추가 튜닝을 막는다.
def assert_test_unopened(root):
    if (Path(root)/'test_opened.json').exists():
        raise RuntimeError('이 실험의 시험 자료가 이미 개방됐습니다. 같은 시험 점수를 보며 재탐색하지 마세요. 별도 독립 평가 설계가 필요합니다.')


# 포함 차량·시점 간격·최소 과거 조건을 비교한다. 모델 점수로 데이터 조건을 고르지 않는다.
def preprocessing_diagnostics(sources,root,seed=42):
    """후보는 동일 정렬과 중첩된 차량 집합으로 비교. 라벨·표본수만 진단하고 모델 점수는 사용하지 않음."""
    root=Path(root);rows=[];quality=[]
    for key,path in sources.items():
        df,mapping,q=read_source(path,key);quality.append(q);tracks=create_tracks(df);fps=SPECS[key]['fps']
        for floor,stride in itertools.product([5,6],[.5,1.]):
            anchors={v:valid_anchor_indices(tr,fps,floor,5,stride) for v,tr in tracks.items()}
            eligible=np.array([v for v,a in anchors.items() if len(a)],dtype=np.int64)
            order=np.random.default_rng(seed).permutation(eligible)
            label_counts={};anchor_counts={}
            # 라벨 계산을 최대300대에 한 번만 수행하고 그 prefix를 재사용.
            for v in order[:300]:
                counts=np.zeros(3,dtype=np.int64)
                for i in anchors[v]:counts[make_labels(tracks[v],int(i),key)[0]-1]+=1
                label_counts[int(v)]=counts;anchor_counts[int(v)]=len(anchors[v])
            for n in [100,200,300]:
                available=len(eligible)>=n;selected=order[:n] if available else order
                counts=sum((label_counts[int(v)] for v in selected[:300]),np.zeros(3,dtype=np.int64))
                total=int(counts.sum())
                rows.append({'candidate':f'D{n}_S{stride:g}_H{floor}','dataset':key,'n_ego':n,'stride_seconds':stride,
                    'history_floor_seconds':floor,'eligible_vehicles':len(eligible),'available':bool(available),
                    'anchors':total,'label1':int(counts[0]),'label2':int(counts[1]),'label3':int(counts[2]),
                    'nonkeep_percent':100*float(counts[1:].sum())/total if total else np.nan,
                    'class_dominance_percent':100*float(counts.max())/total if total else np.nan,
                    'approx_train_batches_per_epoch_128':int(math.ceil(total*.7/128))})
        print(key,'데이터 후보 진단 완료',flush=True)
    table=pd.DataFrame(rows);folder=root/'design';folder.mkdir(parents=True,exist_ok=True)
    table.to_csv(folder/'data_candidate_diagnostics.csv',index=False,encoding='utf-8-sig')
    json_write(folder/'raw_quality.json',quality)
    pd.DataFrame(SOURCE_TABLE).to_csv(folder/'parameter_rationale.csv',index=False,encoding='utf-8-sig')
    json_write(folder/'diagnostic_sources.json',{k:{'name':Path(p).name,'sha256':file_sha256(p)} for k,p in sources.items()})
    return table


# 세 데이터에서 가능한 후보와 선택 이유를 저장하고 도중 변경을 막는다.
def freeze_data_protocol(root,sources,choice,reason,seed=42):
    assert_test_unopened(root);root=Path(root)
    if not reason or len(reason.strip())<15:raise ValueError('진단표에서 확인한 차량수·라벨분포·계산량 근거를 DATA_DECISION_REASON에 작성하세요.')
    table=pd.read_csv(root/'design'/'data_candidate_diagnostics.csv')
    candidate=f"D{choice['n_ego']}_S{choice['anchor_stride_seconds']:g}_H{choice['history_floor_seconds']}"
    chosen=table[table.candidate==candidate]
    if len(chosen)!=3 or not chosen.available.all():raise ValueError('세 데이터에서 확보 가능한 진단 후보를 선택하세요.')
    old_sources=json.loads((root/'design'/'diagnostic_sources.json').read_text(encoding='utf-8'))
    current={k:{'name':Path(p).name,'sha256':file_sha256(p)} for k,p in sources.items()}
    if current!=old_sources:raise ValueError('진단 후 원본 데이터가 바뀌었습니다.')
    settings={**choice,'seed':seed,'history_seconds':[3,5],'future_seconds':[3,5]}
    packet={'version':VERSION,'settings':settings,'source_files':current,'reason':reason,'diagnostic_rows':chosen.to_dict('records')}
    path=root/'data_protocol.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))['fingerprint']!=fingerprint(packet):
        raise ValueError('고정한 데이터 프로토콜과 다릅니다. RUN_NAME을 바꾸고 새 독립 설계로 관리하세요.')
    packet['fingerprint']=fingerprint(packet);json_write(path,packet);return settings


# 구조·학습률·배치·dropout을 하나의 후보 설정으로 묶는다.
def make_recipe(profile,lr,batch,dropout,recipe_id):
    return {'recipe_id':recipe_id,'profile':profile,'architecture':{**PROFILES[profile],'dropout':float(dropout)},
            'learning_rate':float(lr),'batch_size':int(batch)}


# 기준 후보2개를 우선 넣고 고정된 무작위 순서에서 중복 없는 후보를 추가한다.
def coarse_candidates(count=4,search_seed=2026):
    if not 2<=count<=54:raise ValueError('1차 후보 수는 2~54')
    selected=[make_recipe('course',.001,128,.3,'C01'),make_recipe('paper',.001,128,0.,'C02')]
    if count==2:return selected
    pool=list(itertools.product(PROFILES,[.0003,.001,.003],[32,64,128],[0.,.1,.3]))
    rng=np.random.default_rng(search_seed);rng.shuffle(pool)
    used={(r['profile'],r['learning_rate'],r['batch_size'],r['architecture']['dropout']) for r in selected}
    for profile,lr,batch,dropout in pool:
        if (profile,lr,batch,dropout) in used:continue
        selected.append(make_recipe(profile,lr,batch,dropout,f'C{len(selected)+1:02d}'))
        if len(selected)==count:break
    return selected[:count]


# 후보·학습 예산·반복 seed·선택 규칙을 고정해 실행 중 비교 기준 변경을 방지한다.
def tuning_contract(root,coarse,settings):
    """후보 수·seed·예산·선택 규칙을 함께 고정해 실행 도중 임의 변경을 막는다."""
    root=Path(root)
    protocol=json.loads((root/'data_protocol.json').read_text(encoding='utf-8'))
    assert_test_unopened(root)
    obj={'version':VERSION,'data_fingerprint':protocol['fingerprint'],'coarse_candidates':coarse,
         'settings':settings,'representative_condition':{'history_seconds':3,'future_seconds':5},
         'selection':'complete recipes only; mean dataset/seed NLL rank, RMSE rank, MAE rank, parameter count'}
    sig=fingerprint(obj);file=root/'tuning'/'search_contract.json';obj['fingerprint']=sig
    if file.exists() and json.loads(file.read_text(encoding='utf-8'))['fingerprint']!=sig:
        raise ValueError('탐색 후보/예산/seed/데이터/선택 규칙이 이전 실행과 달라졌습니다. 새 RUN_NAME이 필요합니다.')
    json_write(file,obj);return obj


# 후보별·seed별·데이터별 학습 후 검증 지표만 기록한다. 시험 점수는 선택에 쓰지 않는다.
def run_tuning_stage(root,conditions,recipes,stage,seeds,pretrain_epochs,main_epochs,max_jobs=1):
    """1차/2차 반복. 모든 목적함수는 검증 집합에서만 계산한다."""
    assert_test_unopened(root);root=Path(root)
    if not (root/'data_protocol.json').exists():raise RuntimeError('먼저 데이터 프로토콜을 고정하고 전처리하세요.')
    for key in SPECS:
        if not (root/'prepared'/key/'manifest.json').exists():raise RuntimeError('세 데이터 전처리를 완료하세요.')
    rows=conditions[(conditions.history_seconds==3)&(conditions.future_seconds==5)].to_dict('records')
    if len(rows)!=3:raise ValueError('1차/2차 비교는 사전 지정한 H3 F5를 세 데이터에서 사용합니다.')
    stage_dir=root/'tuning'/stage;stage_dir.mkdir(parents=True,exist_ok=True)
    done=0;last=None
    for recipe in recipes:
        for seed in seeds:
            trial_root=stage_dir/recipe['recipe_id']/f'seed_{seed}'
            for row in rows:
                record_path=trial_root/'records'/f"{row['dataset']}.json"
                if record_path.exists():continue
                if max_jobs is not None and done>=max_jobs:return collect_tuning_records(root,stage),last
                settings={'seed':int(seed),'learning_rate':recipe['learning_rate'],'batch_size':recipe['batch_size'],
                    'pretrain_epochs':pretrain_epochs,'main_epochs':main_epochs}
                rec={'recipe_id':recipe['recipe_id'],'stage':stage,'dataset':row['dataset'],'seed':int(seed),
                     'profile':recipe['profile'],'learning_rate':recipe['learning_rate'],'batch_size':recipe['batch_size'],
                     'dropout':recipe['architecture']['dropout'],'pretrain_epochs':pretrain_epochs,'main_epochs':main_epochs}
                try:
                    trained=train_experiment(row,trial_root,settings,recipe['architecture'],data_root=root)
                    evaluated=evaluate_experiment(row,trial_root,recipe['architecture'],batch_size=128,split='val',data_root=root)
                    rec.update({'status':'ok','validation_nll':evaluated['NLL_feet'],'validation_rmse_m':evaluated['RMSE_m_course'],
                        'validation_mae_m':evaluated['MAE_m_course'],'parameters':trained['parameters'],'best_epoch':trained['best_epoch']})
                    plot_learning(trial_root,row['experiment'])
                except (FloatingPointError,RuntimeError) as exc:
                    # 수치 실패도 실패 기록으로 남김. 점수가 없는 후보를 유리한 데이터만으로 비교하지 않음.
                    rec.update({'status':'failed','error':str(exc)});print('후보 실패:',rec,flush=True)
                json_write(record_path,rec);done+=1;last={'trial_root':str(trial_root),'experiment':row['experiment'],'record':rec}
    return collect_tuning_records(root,stage),last


# 각 학습의 성공·실패 기록을 모아 탐색 결과 CSV를 만든다.
def collect_tuning_records(root,stage):
    rows=[]
    for p in sorted((Path(root)/'tuning'/stage).glob('*/seed_*/records/*.json')):
        rows.append(json.loads(p.read_text(encoding='utf-8')))
    df=pd.DataFrame(rows)
    if len(df):df.to_csv(Path(root)/'tuning'/f'{stage}_results.csv',index=False,encoding='utf-8-sig')
    return df


# 모든 데이터·반복에 성공한 후보만 포함하고 데이터·seed 안의 순위를 균등 평균한다.
def rank_recipes(df,recipes,seeds):
    """세 데이터·모든 반복 seed가 성공한 후보만 같은 블록 안에서 순위를 비교."""
    if df.empty:return pd.DataFrame(),False
    expected={(r['recipe_id'],key,int(seed)) for r in recipes for key in SPECS for seed in seeds}
    present=set(zip(df.recipe_id,df.dataset,df.seed.astype(int)))
    ready=expected<=present
    ok=df[df.status=='ok'].copy()
    eligible=[]
    for r in recipes:
        got=set(zip(ok.loc[ok.recipe_id==r['recipe_id'],'dataset'],ok.loc[ok.recipe_id==r['recipe_id'],'seed'].astype(int)))
        if got=={(key,int(seed)) for key in SPECS for seed in seeds}:eligible.append(r['recipe_id'])
    ok=ok[ok.recipe_id.isin(eligible)]
    if ok.empty:return pd.DataFrame(),ready
    for metric in ['validation_nll','validation_rmse_m','validation_mae_m']:
        ok[metric+'_rank']=ok.groupby(['dataset','seed'])[metric].rank(method='average')
    rank=ok.groupby('recipe_id').agg(mean_nll_rank=('validation_nll_rank','mean'),mean_rmse_rank=('validation_rmse_m_rank','mean'),
        mean_mae_rank=('validation_mae_m_rank','mean'),parameters=('parameters','mean'),completed_blocks=('seed','size')).reset_index()
    rank=rank.sort_values(['mean_nll_rank','mean_rmse_rank','mean_mae_rank','parameters','recipe_id']).reset_index(drop=True)
    return rank,ready


# 1차 선별 학습률의1배·0.5배·2배를 후보로 만들고 지정 범위 안으로 제한한다.
def refinement_candidates(coarse_ranking,coarse,count=3):
    if coarse_ranking.empty:raise ValueError('성공한 1차 후보 없음')
    winner=next(r for r in coarse if r['recipe_id']==coarse_ranking.iloc[0].recipe_id)
    result=[];seen=set()
    for factor in [1.,.5,2.]:
        lr=float(np.clip(winner['learning_rate']*factor,.0001,.003))
        if lr in seen:continue
        seen.add(lr);result.append(make_recipe(winner['profile'],lr,winner['batch_size'],winner['architecture']['dropout'],f'R{len(result)+1:02d}'))
    # 상한에서 값이 겹치면 차순위 1차 후보로 예산을 채운다.
    signatures={fingerprint({k:v for k,v in r.items() if k!='recipe_id'}) for r in result}
    for rid in coarse_ranking.recipe_id:
        r=next(x for x in coarse if x['recipe_id']==rid);sig=fingerprint({k:v for k,v in r.items() if k!='recipe_id'})
        if sig not in signatures:
            x=json.loads(json.dumps(r));x['recipe_id']=f'R{len(result)+1:02d}';result.append(x);signatures.add(sig)
        if len(result)>=count:break
    return result[:count]


# 2차 검증 순위에서 선택한 공통 구조와 최종 학습 조건을 고정한다.
def freeze_final_selection(root,rank,recipes,seeds,final_budget):
    assert_test_unopened(root)
    if rank.empty:raise ValueError('최종 후보 순위가 없습니다.')
    winner=next(r for r in recipes if r['recipe_id']==rank.iloc[0].recipe_id)
    contract=json.loads((Path(root)/'tuning'/'search_contract.json').read_text(encoding='utf-8'))
    data=json.loads((Path(root)/'data_protocol.json').read_text(encoding='utf-8'))
    packet={'version':VERSION,'winner':winner,'confirmation_seeds':list(seeds),'ranking':rank.to_dict('records'),
        'training':{'seed':42,'learning_rate':winner['learning_rate'],'batch_size':winner['batch_size'],**final_budget},
        'search_fingerprint':contract['fingerprint'],'data_fingerprint':data['fingerprint'],
        'selection_basis':'validation-only; H3/F5 representative condition; equal dataset/seed rank weighting; no test access'}
    sig=fingerprint(packet);packet['fingerprint']=sig;file=Path(root)/'final_protocol.json'
    if file.exists() and json.loads(file.read_text(encoding='utf-8'))['fingerprint']!=sig:raise ValueError('최종 확정 설정이 달라졌습니다.')
    json_write(file,packet);return packet


# 확정 파일의 변경 여부와 데이터 프로토콜 일치를 검사한 뒤 설정을 읽는다.
def load_final_selection(root):
    root=Path(root);p=root/'final_protocol.json'
    if not p.exists():raise RuntimeError('1차·2차 비교 후 최종 설정을 먼저 고정하세요.')
    obj=json.loads(p.read_text(encoding='utf-8'));check={k:v for k,v in obj.items() if k!='fingerprint'}
    if fingerprint(check)!=obj['fingerprint']:raise ValueError('최종 설정 파일이 변경되었습니다.')
    data=json.loads((root/'data_protocol.json').read_text(encoding='utf-8'))
    if obj['data_fingerprint']!=data['fingerprint']:raise ValueError('탐색과 최종 실험의 데이터 프로토콜 불일치')
    return obj


# 12조건 완료·가중치·구조·학습설정·자료 일치를 확인하고 시험 개방을 기록한다.
def open_final_test(root,conditions):
    """학습 완료·선택 고정 확인 후 시험 개방 기록. 이후 튜닝을 차단."""
    root=Path(root);selection=load_final_selection(root)
    for row in conditions.to_dict('records'):
        out=root/'experiments'/row['experiment']
        if not (out/'complete.json').exists():raise RuntimeError('12조건의 최종 학습·검증을 모두 완료하세요.')
        if not (out/'best.pt').is_file():raise FileNotFoundError('최종 학습 가중치 누락')
        cfg=json.loads((out/'config.json').read_text(encoding='utf-8'))
        completed=json.loads((out/'complete.json').read_text(encoding='utf-8'))
        if completed['fingerprint']!=cfg['fingerprint']:raise ValueError('완료 기록·설정 불일치')
        if cfg['architecture']!=selection['winner']['architecture'] or cfg['training']!=selection['training']:
            raise ValueError('최종 12조건 중 선택한 구조/학습조건과 다른 모델이 있습니다.')
        prepared=json.loads((root/'prepared'/row['dataset']/'manifest.json').read_text(encoding='utf-8'))
        if cfg['prepared_fingerprint']!=prepared['fingerprint']:raise ValueError('모델과 전처리 데이터 불일치')
    file=root/'test_opened.json';obj={'selection_fingerprint':selection['fingerprint'],'test_use':'final reporting only; tuning now blocked'}
    if file.exists() and json.loads(file.read_text(encoding='utf-8'))!=obj:raise ValueError('다른 선택으로 시험 자료를 다시 열 수 없습니다.')
    json_write(file,obj)


# 데이터별 차량 수 증가에 따른 공통 예측 사례 수와 계산 규모를 시각화한다.
def plot_design_diagnostics(root,table):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,key in zip(axes,SPECS):
        sub=table[(table.dataset==key)&table.available]
        for (floor,stride),g in sub.groupby(['history_floor_seconds','stride_seconds']):
            ax.plot(g.n_ego,g.anchors,'o-',label=f'hist floor {floor}s / stride {stride}s')
        ax.set(title=key,xlabel='Selected Ego vehicles',ylabel='Common anchors');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(Path(root)/'design'/'data_size_diagnostics.png',dpi=160,bbox_inches='tight');plt.show()

# ── 코드 셀 설명 ──
# 과거 궤적을 배치로 묶고, 공유 Encoder와 Social CNN·행동 조건 Decoder를 정의한다.
# 출력5개는 평균x·y, 역표준편차x·y, 상관계수다.
# 함수·클래스 정의만 수행하며 이 셀에서는 학습하지 않는다.

# PyTorch 데이터셋·모델·학습·평가
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


# Python·NumPy·PyTorch의 학습 무작위 상태를 설정한다. 환경 간 완전 동일 결과를 보장하지는 않는다.
def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True


# 저장 배열과 전체 차량 궤적에서 Ego·이웃 과거와 Ego 미래 정답을 읽는 데이터셋이다.
class TrajectoryDataset(Dataset):
    """실습 두 Dataset을 공통 열 순서로 정리. 주변 입력은 현재까지의 완전한 과거만 조회."""
    # 초기화 단계에서 입력 길이·자료 경로 또는 레이어 크기를 저장한다. 학습은 별도 루프에서 수행한다.
    def __init__(self,features,tracks,key,h,f,enc_size=128):
        self.D=np.load(features) if isinstance(features,(str,Path)) else features
        if isinstance(tracks,(str,Path)):
            with Path(tracks).open('rb') as fh:self.T=pickle.load(fh)
        else:self.T=tracks
        self.key=key;self.fps=SPECS[key]['fps'];self.ds=SPECS[key]['ds'];self.th=h*self.fps;self.tf=f*self.fps
        self.nh=self.th//self.ds+1;self.nf=self.tf//self.ds;self.enc_size=enc_size
    # 예측 시작점 기준으로 저장된 사례 개수를 반환한다.
    def __len__(self):return len(self.D)
    # 지정 프레임의 좌표를 현재 Ego 위치 기준 상대좌표로 바꾸고 연속성을 확인한다.
    def coordinates(self,vid,t,offsets,origin,required=False):
        tr=self.T.get(int(vid))
        if int(vid)==0 or tr is None:return np.empty((0,2),np.float32)
        frames=t+offsets;ix=np.searchsorted(tr[:,0],frames)
        if np.any(ix>=len(tr)) or not np.array_equal(tr[ix,0],frames):
            if required:raise ValueError(f'연속 궤적 없음: vehicle={vid},frame={t}')
            return np.empty((0,2),np.float32)
        # 다운샘플 중간 프레임 누락도 확인 (행 간격을 시간으로 오해하지 않음).
        a=np.searchsorted(tr[:,0],frames[0]);b=np.searchsorted(tr[:,0],frames[-1])
        if b-a!=frames[-1]-frames[0]:
            if required:raise ValueError('프레임 누락을 가로지르는 샘플')
            return np.empty((0,2),np.float32)
        return (tr[ix,2:4]-origin).astype(np.float32)
    # 한 예측 사례의 과거·미래·이웃·행동 정답과 차량/시점 정보를 반환한다.
    def __getitem__(self,index):
        r=self.D[index];origin=r[4:6];t=int(r[2]);vid=int(r[1])
        hist=self.coordinates(vid,t,np.arange(-self.th,1,self.ds),origin,True)
        fut=self.coordinates(vid,t,np.arange(self.ds,self.tf+1,self.ds),origin,True)
        neighbors=[self.coordinates(int(n),t,np.arange(-self.th,1,self.ds),origin) for n in r[8:]]
        return hist,fut,neighbors,int(r[6])-1,int(r[7])-1,(vid,t)
    # 길이가 같은 사례를 시간×배치×좌표 형태로 묶고 이웃 위치 마스크를 만든다.
    def collate_fn(self,samples):
        batch=len(samples);hist=torch.zeros(self.nh,batch,2);fut=torch.zeros(self.nf,batch,2)
        mask=torch.zeros(batch,3,13,self.enc_size,dtype=torch.bool);lat=torch.zeros(batch,3);lon=torch.zeros(batch,2)
        op=torch.ones(self.nf,batch,2);neighbors=[];metadata=[]
        for b,(h,f,ns,la,lo,meta) in enumerate(samples):
            if h.shape!=(self.nh,2) or f.shape!=(self.nf,2):raise ValueError('입출력 형상 불일치')
            hist[:,b]=torch.from_numpy(h);fut[:,b]=torch.from_numpy(f);lat[b,la]=1;lon[b,lo]=1;metadata.append(meta)
            for grid,n in enumerate(ns):
                if len(n)==self.nh:mask[b,grid//13,grid%13,:]=True;neighbors.append(n)
        nbr=torch.from_numpy(np.stack(neighbors,axis=1)) if neighbors else torch.zeros(self.nh,0,2)
        return hist,nbr,mask,lat,lon,fut,op,torch.tensor(metadata,dtype=torch.int64)


# Ego·이웃의 공유LSTM 인코딩과 격자CNN 정보를 결합해 행동별 미래 분포를 출력한다.
class SocialPoolingLSTM(nn.Module):
    """실습 highwayNet/RoundNet 구조. 클래스 이름만 공통화하고 12조건의 용량·dropout을 통일."""
    # 초기화 단계에서 입력 길이·자료 경로 또는 레이어 크기를 저장한다. 학습은 별도 루프에서 수행한다.
    def __init__(self,out_length,architecture):
        super().__init__();a=architecture;self.out_length=int(out_length);self.enc_size=a['encoder_size']
        self.ip_emb=nn.Linear(2,a['input_embedding_size'])
        self.enc_lstm=nn.LSTM(a['input_embedding_size'],self.enc_size,1)
        self.dyn_emb=nn.Linear(self.enc_size,a['dyn_embedding_size'])
        self.soc_conv=nn.Conv2d(self.enc_size,a['soc_conv_depth'],3)
        self.conv_3x1=nn.Conv2d(a['soc_conv_depth'],a['conv_3x1_depth'],(3,1))
        self.soc_maxpool=nn.MaxPool2d((2,1),padding=(1,0))
        self.soc_size=5*a['conv_3x1_depth'];self.context_size=self.soc_size+a['dyn_embedding_size']
        self.dec_lstm=nn.LSTM(self.context_size+5,a['decoder_size'],1)
        self.op=nn.Linear(a['decoder_size'],5);self.op_lat=nn.Linear(self.context_size,3);self.op_lon=nn.Linear(self.context_size,2)
        self.act=nn.LeakyReLU(0.1);self.dropout=nn.Dropout(a['dropout'])
    # 같은 Encoder로 Ego와 이웃을 인코딩하고 격자CNN 특징과 행동 확률을 만든다.
    def encode(self,hist,nbrs,mask):
        _,(hidden,_)=self.enc_lstm(self.act(self.ip_emb(hist)))
        ego=self.dropout(self.act(self.dyn_emb(hidden[-1])))
        if nbrs.shape[1]:
            _,(hidden,_)=self.enc_lstm(self.act(self.ip_emb(nbrs)));nbr=self.dropout(hidden[-1])
        else:nbr=hist.new_zeros((0,self.enc_size))
        if int(mask.sum())!=nbr.numel():raise ValueError('주변차량 순서와 마스크의 크기가 다릅니다.')
        social=hist.new_zeros(mask.shape).masked_scatter(mask,nbr.reshape(-1)).permute(0,3,2,1)
        social=self.soc_maxpool(self.act(self.conv_3x1(self.act(self.soc_conv(social)))))
        social=self.dropout(social.reshape(hist.shape[1],self.soc_size))
        context=torch.cat([social,ego],dim=1)
        return context,torch.softmax(self.op_lat(context),1),torch.softmax(self.op_lon(context),1)
    # 인코딩 문맥과 횡3·종2 행동 조건을 반복 입력해 미래 각 시점의 분포를 출력한다.
    def decode(self,context,lat,lon):
        inp=torch.cat([context,lat,lon],1).unsqueeze(0).repeat(self.out_length,1,1)
        output,_=self.dec_lstm(inp);raw=self.op(output)
        # 원 손실식의 exp 출력은 표준편차가 아니라 역표준편차(precision scale).
        # overflow/완전상관 방지를 위한 범위 제한 외의 분포 모델은 동일.
        # 수치 범위 제한은overflow 방지용이다. 결과는표준편차가 아니라 그 역수다.
        inverse_std=torch.exp(raw[...,2:4].clamp(-7,7))
        rho=torch.tanh(raw[...,4:5]).clamp(-.999,.999)
        return torch.cat([raw[...,:2],inverse_std,rho],-1)
    # 학습은 정답 행동 조건1개, 평가 모드는6개 행동 조합을 모두 계산한다.
    def forward(self,hist,nbrs,mask,lat=None,lon=None,all_modes=False):
        context,lp,op=self.encode(hist,nbrs,mask)
        if not all_modes:
            if lat is None or lon is None:raise ValueError('학습용 운전행동 라벨이 필요합니다.')
            return self.decode(context,lat,lon),lp,op
        modes=[]
        for lo in range(2):
            for la in range(3):
                lat=context.new_zeros((len(context),3));lon=context.new_zeros((len(context),2));lat[:,la]=1;lon[:,lo]=1
                modes.append(self.decode(context,lat,lon))
        return torch.stack(modes),lp,op


# 역표준편차로 표현한 이변량 정규분포의 음의 로그밀도를 시점별로 계산한다.
def gaussian_nll(pred,true):
    """실습 maskedNLL과 같은 이변량 Gaussian NLL. 단위: feet 좌표의 밀도 기준."""
    error=true-pred[...,:2];px,py=pred[...,2],pred[...,3];rho=pred[...,4]
    denom=(1-rho.square()).clamp_min(1e-6)
    q=(px*error[...,0]).square()+(py*error[...,1]).square()-2*rho*px*py*error[...,0]*error[...,1]
    return .5*q/denom-torch.log(px)-torch.log(py)+.5*torch.log(denom)+math.log(2*math.pi)


# 행동 조합 확률과6개 분포를 결합한다. 로그합지수로 수치적으로 안정하게 계산한다.
def mixture_nll(modes,lp,op,true):
    weights=(op[:,:,None]*lp[:,None,:]).reshape(-1,6).clamp_min(1e-12)
    logp=-gaussian_nll(modes,true.unsqueeze(0))+torch.log(weights.T)[:,None,:]
    return -torch.logsumexp(logp,dim=0)


# 미래 정답과 가장 가까운 모드가 아니라 예측 행동 확률이 최대인 모드를 선택한다.
def select_map(modes,lp,op):
    # 미래 정답에 가장 가까운 모드가 아니라 예측한 행동확률이 가장 큰 모드 선택.
    ix=(op.argmax(1)*3+lp.argmax(1));return modes[ix,:,torch.arange(len(ix),device=ix.device),:].permute(1,0,2)


# 입력·정답 텐서를CPU 또는GPU로 이동하고 차량/시점 식별정보는CPU에 유지한다.
def to_device(batch,device):
    return [b.to(device) for b in batch[:-1]]+[batch[-1]]


# 차량 분할별 배열을 읽어 일정한 배치 구성과 재현 가능한 섞기를 적용한다.
def create_loader(prepared,key,h,f,split,architecture,batch_size,shuffle=False,seed=42):
    names={'train':'Train','val':'Val','test':'Test'};prepared=Path(prepared)
    ds=TrajectoryDataset(prepared/f'{names[split]}Set_traj.npy',prepared/'tracks.pkl',key,h,f,architecture['encoder_size'])
    g=torch.Generator().manual_seed(seed)
    # num_workers=0은 VS Code/Colab/Windows에서 동일하게 동작하며 숨은 worker 오류를 피함.
    return DataLoader(ds,batch_size=batch_size,shuffle=shuffle,num_workers=0,collate_fn=ds.collate_fn,generator=g)

# ── 코드 셀 설명 ──
# 학습·검증·시험 평가·그림 저장과 작은 결과 공유 파일 생성 함수를 정의한다.
# MSE 사전학습 후 정답 행동 조건 NLL+BCE로 학습하고, 검증 혼합 NLL로 가중치를 고른다.
# 시험 평가는 미래 행동 정답을 예측 입력으로 주지 않는다.

# 기울기를 계산하지 않고 검증 손실을 집계한다. 본학습 검증은 혼합NLL이다.
def validation_pass(model,loader,device,phase):
    model.eval();total=0.;count=0
    with torch.no_grad():
        for raw in loader:
            hist,nbr,mask,lat,lon,fut,op,meta=to_device(raw,device);valid=op[...,0]
            if phase=='pretrain':
                pred,_,_=model(hist,nbr,mask,lat,lon);loss=(pred[...,:2]-fut).square().sum(-1)
            else:
                modes,lp,lop=model(hist,nbr,mask,all_modes=True);loss=mixture_nll(modes,lp,lop,fut)
            if not torch.isfinite(loss).all():raise FloatingPointError('검증 손실 비정상')
            total+=float((loss*valid).sum());count+=float(valid.sum())
    if count==0:raise ValueError('유효한 검증 시점 없음')
    return total/count


# 모델·시간조건·학습설정·전처리 기록을 묶어 잘못된 결과 재사용을 방지한다.
def experiment_config(row,settings,architecture,root,data_root=None):
    key=row['dataset'];m=json.loads((Path(data_root or root)/'prepared'/key/'manifest.json').read_text(encoding='utf-8'))
    return {'version':VERSION,'condition':dict(row),'training':settings,'architecture':architecture,'prepared_fingerprint':m['fingerprint']}


# Adam 학습과 검증·최선 가중치 저장·중단 재개를 한 조건 단위로 수행한다.
def train_experiment(row,root,settings,architecture,data_root=None):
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
    model=SocialPoolingLSTM(row['out_length'],architecture).to(device)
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


# 학습 완료 기록만 읽으며 미완료 조건을 임의 점수로 채우지 않는다.
def read_validation_table(root,conditions):
    records=[]
    for exp in conditions.experiment:
        p=Path(root)/'experiments'/exp/'complete.json'
        if p.exists():records.append(json.loads(p.read_text(encoding='utf-8')))
    return pd.DataFrame(records)


# MSE 사전학습과 본학습을 별도 패널에 그려 목적함수 전환을 구분한다.
def plot_learning(root,experiment):
    import matplotlib.pyplot as plt
    out=Path(root)/'experiments'/experiment;df=pd.read_csv(out/'history.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,phase in zip(axes,['pretrain','main']):
        d=df[df.phase==phase];ax.plot(d.epoch,d.train_loss,label='Train');ax.plot(d.epoch,d.val_loss,label='Validation')
        ax.set(title=f'{phase}: MSE' if phase=='pretrain' else 'main: train NLL+BCE / val mixture NLL',xlabel='Epoch',ylabel='Loss');ax.legend();ax.grid(alpha=.2)
    fig.suptitle(experiment);fig.tight_layout();fig.savefig(out/'learning_curve.png',dpi=160,bbox_inches='tight');plt.show()


# 정답 행동 없는 예측으로MAE·RMSE·혼합NLL과 최근1초 일정속도 기준을 평가한다.
def evaluate_experiment(row,root,architecture,batch_size=128,split='test',data_root=None):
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
    model=SocialPoolingLSTM(row['out_length'],architecture).to(device);model.load_state_dict(state['model']);model.eval()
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


# 저장된 시점별 지표와 예측 배열만 읽어 그래프를 생성한다.
def plot_test_outputs(root,row):
    import matplotlib.pyplot as plt
    out=Path(root)/'experiments'/row['experiment'];d=pd.read_csv(out/'test_metrics_by_time.csv')
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    axes[0].plot(d.seconds,d.rmse_m,label='CSP-LSTM');axes[0].plot(d.seconds,d.cv_rmse_m,label='Constant velocity');axes[0].legend();axes[0].set(ylabel='RMSE (m)')
    axes[1].plot(d.seconds,d.mae_m);axes[1].set(ylabel='MAE: |dx|+|dy| (m)')
    axes[2].plot(d.seconds,d.nll_feet);axes[2].set(ylabel='NLL (feet density)')
    for ax in axes:ax.set_xlabel('Future time (s)');ax.grid(alpha=.2)
    fig.suptitle(row['experiment']);fig.tight_layout();fig.savefig(out/'test_errors.png',dpi=160,bbox_inches='tight');plt.show()
    with np.load(out/'test_predictions.npz') as z:
        # 동일한 선택 규칙: 고정된 앞쪽 첫 사례. 작은 오차 사례를 골라 보여주지 않음.
        hist=z['observed_ft'][0]*FT_TO_M;true=z['actual_ft'][0]*FT_TO_M;pred=z['predicted_ft'][0]*FT_TO_M;meta=z['metadata'][0]
    fig,ax=plt.subplots(figsize=(6,5));ax.plot(hist[:,0],hist[:,1],'o-',label='Observed',markersize=2);ax.plot(np.r_[0,true[:,0]],np.r_[0,true[:,1]],label='Actual future');ax.plot(np.r_[0,pred[:,0]],np.r_[0,pred[:,1]],'--',label='Predicted future');ax.scatter([0],[0],c='black',s=25)
    ax.set(xlabel='Relative x (m)',ylabel='Relative y (m)',title=f"{row['experiment']} | vehicle {meta[0]}, frame {meta[1]}");ax.axis('equal');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'trajectory_example.png',dpi=160,bbox_inches='tight');plt.show()


# 설정·전처리·완료 결과를 작은JSON으로 모아 공유한다. 원본과 가중치는 포함하지 않는다.
def export_feedback(root,stage,extra=None):
    """사용자가 보내줄 작은 요약 파일. 원본 데이터나 전체 모델을 보낼 필요 없음."""
    root=Path(root);payload={'stage':stage,'version':VERSION,'python':platform.python_version(),'torch':torch.__version__,
        'cuda_available':torch.cuda.is_available(),'run_directory':str(root),'extra':extra or {}}
    manifest=[]
    for key in SPECS:
        p=root/'prepared'/key/'manifest.json'
        if p.exists():manifest.append(json.loads(p.read_text(encoding='utf-8')))
    payload['preparation']=manifest
    for name in ['validation_results.csv','test_results.csv']:
        p=root/'results'/name
        if p.exists():payload[name]=pd.read_csv(p).to_dict('records')
    file=root/'feedback'/f'{stage}.json';json_write(file,payload)
    print(f'결과 공유 파일: {file}');return payload

