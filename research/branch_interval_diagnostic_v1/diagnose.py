"""Validation-only branch-error diagnosis. Never trains or alters protected inputs."""
from pathlib import Path
import os, sys, json, csv, hashlib, math, time, gc, argparse
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'benchmark'))
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
cv2.setNumThreads(1)
SEEDS = (23, 42, 7)
WS = (4, 8, 16)
RHO = .25
PERMUTATIONS = 64

def require(condition, text):
    if not condition: raise RuntimeError(text)
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):h.update(chunk)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,r):
    with Path(p).open('x',encoding='utf-8') as f:
        json.dump(r,f,ensure_ascii=False,indent=2,allow_nan=False)
def csv_read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csv_write(p,rows):
    with Path(p).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def masks_to_paths(gt):
    sk = skeletonize(gt,method='zhang')
    degree = ndi.convolve(sk.astype(np.uint8),np.ones((3,3),np.uint8),mode='constant')-sk.astype(np.uint8)
    junction=sk & (degree>=3)
    core=sk & ~junction
    coordinates=np.argwhere(core)
    lookup=np.full(core.shape,-1,np.int32)
    lookup[core]=np.arange(len(coordinates))
    adjacency=[]
    height,width=core.shape
    for y,x in coordinates:
        near=[]
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                if dy==dx==0:continue
                yy,xx=int(y+dy),int(x+dx)
                if 0<=yy<height and 0<=xx<width and lookup[yy,xx]>=0:near.append(int(lookup[yy,xx]))
        require(len(near)<=2,'Graph degree after junction removal exceeds2')
        adjacency.append(near)
    visited=np.zeros(len(coordinates),bool);paths=[]
    starts=[i for i,n in enumerate(adjacency) if len(n)<=1]+[i for i,n in enumerate(adjacency) if len(n)==2]
    for start in starts:
        if visited[start]:continue
        ordered=[];previous=-1;current=start;cycle=False
        while True:
            require(not visited[current],'Path visited twice')
            visited[current]=True;ordered.append(current)
            candidates=[i for i in adjacency[current] if i!=previous]
            if not candidates:break
            nxt=candidates[0]
            if nxt==start:cycle=True;break
            require(not visited[nxt],'Unexpected path merge')
            previous,current=current,nxt
        paths.append((coordinates[np.asarray(ordered)],cycle))
    require(visited.all(),'Unvisited branch pixels')
    require(sum(len(p) for p,_ in paths)+int(junction.sum())==int(sk.sum()),'Skeleton accounting failed')
    return sk,junction,paths

def windows(values,w,cycle=False):
    a=np.atleast_2d(values).astype(np.float64)
    n=a.shape[1]
    if n<w:return a.mean(1,keepdims=True)
    if cycle:a=np.concatenate((a,a[:,:w-1]),axis=1)
    cumul=np.concatenate((np.zeros((len(a),1)),np.cumsum(a,axis=1)),axis=1)
    return (cumul[:,w:]-cumul[:,:-w])/w
def tail(values,w,cycle=False):
    a=windows(values,w,cycle)
    k=max(1,math.ceil(RHO*a.shape[1]))
    return np.partition(a,a.shape[1]-k,axis=1)[:,-k:].mean(1)
def run_lengths(missing,cycle=False):
    a=np.asarray(missing,dtype=np.int8)
    edges=np.diff(np.r_[0,a,0])
    lengths=np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)
    if cycle and len(lengths)>1 and a[0] and a[-1]:
        lengths=np.r_[lengths[1:-1],lengths[0]+lengths[-1]]
    return lengths

def synthetic_checks():
    count=0
    for n in (1,3,8,17):
        a=np.arange(n,dtype=float)/3
        for w in WS:
            for cycle in (False,True):
                if n<w:expected=np.array([a.mean()])
                elif cycle:expected=np.array([np.mean(np.take(a,np.arange(t,t+w)%n)) for t in range(n)])
                else:expected=np.array([a[t:t+w].mean() for t in range(n-w+1)])
                require(np.allclose(windows(a,w,cycle)[0],expected),'Window implementation')
                k=max(1,math.ceil(RHO*len(expected)))
                require(np.allclose(tail(a,w,cycle)[0],np.sort(expected)[-k:].mean()),'TopK implementation')
                count+=1
    require(run_lengths([1,1,0,1,1],True).tolist()==[4],'Circular run merge');count+=1
    require(run_lengths([1,1,0,1,1],False).tolist()==[2,2],'Linear run');count+=1
    masks=[]
    m=np.zeros((20,20),bool);m[10,3:16]=1;masks.append(m)
    m=np.zeros((20,20),bool);np.fill_diagonal(m[3:16,3:16],True);masks.append(m)
    m=np.zeros((20,20),bool);m[10,3:16]=1;m[3:11,10]=1;masks.append(m)
    m=np.zeros((20,20),bool)
    for y,x in [(5,7),(6,6),(7,5),(8,6),(9,7),(8,8),(7,9),(6,8)]:m[y,x]=1
    masks.append(m)
    masks.extend([np.zeros((20,20),bool),np.eye(1,dtype=bool)])
    for m in masks:
        sk,j,paths=masks_to_paths(m)
        for p,cyc in paths:
            if len(p)>1:require(np.max(np.abs(np.diff(p,axis=0)))<=1,'Nonadjacent path')
        if len(paths)==1 and len(paths[0][0])==8:require(paths[0][1],'Loop detection')
        count+=1
    p=np.full(16,.9);p[6:10]=.1
    q=np.full(16,.9);q[[1,5,9,13]]=.1
    require(np.isclose((-np.log(p)).mean(),(-np.log(q)).mean()),'Toy matched mean')
    require(tail(-np.log(p),4)[0]>tail(-np.log(q),4)[0],'Toy order discrimination');count+=1
    # Exact branch reversal invariance; circular start invariance.
    for w in WS:
        a=np.arange(20,dtype=float)**2
        require(np.isclose(tail(a,w)[0],tail(a[::-1],w)[0]),'Reversal invariance')
        require(np.isclose(tail(a,w,True)[0],tail(np.roll(a,3),w,True)[0]),'Loop start invariance')
        count+=2
    return {'status':'PASS','checks':count}

def diagnose(prob,gt,graph,seed,name):
    sk,junction,paths=graph
    pred=prob>=128
    tp=int(np.count_nonzero(pred & gt));fp=int(np.count_nonzero(pred&~gt));fn=int(np.count_nonzero(~pred & gt))
    ps=skeletonize(pred,method='zhang')
    tprec=float(np.count_nonzero(ps & gt)/max(1,ps.sum()))
    tsens=float(np.count_nonzero(sk&pred)/max(1,sk.sum()))
    result={'seed':seed,'file':name,'tp':tp,'fp':fp,'fn':fn,
        'dice':2*tp/max(1,2*tp+fp+fn),'precision':tp/max(1,tp+fp),
        'recall':tp/max(1,tp+fn),'fn_error_share':fn/max(1,fp+fn),
        'cldice':2*tprec*tsens/max(1e-15,tprec+tsens),
        'skeleton_recall':tsens,'skeleton_pixels':int(sk.sum()),
        'junction_pixels':int(junction.sum()),'junction_fraction':float(junction.sum()/max(1,sk.sum())),
        'junction_missed':int(np.count_nonzero(junction&~pred)),
        'branch_count':len(paths),'short_branches_lt8':sum(len(p)<8 for p,_ in paths),
        'cycles':sum(cyc for _,cyc in paths)}
    allrun=[];branch_missing=0;eligible_points=0;branch_missed_eligible=0
    obs={w:[] for w in WS};null={w:[] for w in WS}
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'20261127/{seed}/{name}'.encode()).digest()[:8],'little'))
    for coords,cycle in paths:
        y,x=coords.T
        missing=~pred[y,x]
        lengths=run_lengths(missing,cycle)
        allrun.extend(lengths.tolist());branch_missing+=int(missing.sum())
        p=np.clip(prob[y,x].astype(np.float64)/255,1e-6,1-1e-6)
        e=-np.log(p)
        shuffled=None
        if len(coords)>=4:shuffled=rng.permuted(np.broadcast_to(e,(PERMUTATIONS,len(e))),axis=1)
        for w in WS:
            if len(coords)<w:continue
            obs[w].append(float(tail(e,w,cycle)[0]))
            null[w].append(float(tail(shuffled,w,cycle).mean()))
        if len(coords)>=8:
            eligible_points+=len(coords);branch_missed_eligible+=int(missing.sum())
    result.update(branch_points=sum(len(p) for p,_ in paths),branch_missed=branch_missing,
        eligible_points_w8=eligible_points,eligible_missed_w8=branch_missed_eligible,
        missed_runs=len(allrun),longest_missed_run=max(allrun,default=0))
    runs=np.asarray(allrun,dtype=np.int64)
    for threshold in (3,8,16):
        points=int(runs[runs>=threshold].sum())
        result[f'missed_points_in_runs_ge{threshold}']=points
        result[f'missed_run_share_ge{threshold}']=points/max(1,branch_missing)
    for w in WS:
        result[f'eligible_branches_w{w}']=len(obs[w])
        result[f'interval_tail_w{w}']=float(np.mean(obs[w])) if obs[w] else 0.
        result[f'permuted_tail_w{w}']=float(np.mean(null[w])) if null[w] else 0.
        result[f'order_excess_w{w}']=result[f'interval_tail_w{w}']-result[f'permuted_tail_w{w}']
    return result

def summarize(rows):
    require(len(rows)==360,'Expected360 diagnostic rows')
    names=sorted({r['file'] for r in rows})
    require(len(names)==120,'Expected120 unique validation images')
    keys=['dice','precision','recall','fn_error_share','cldice','skeleton_recall',
        'junction_fraction','missed_run_share_ge3','missed_run_share_ge8','missed_run_share_ge16',
        'longest_missed_run','interval_tail_w8','permuted_tail_w8',
        'order_excess_w4','order_excess_w8','order_excess_w16']
    byname={n:[r for r in rows if r['file']==n] for n in names}
    collapsed=[]
    for n,rr in byname.items():
        require(len(rr)==3,'Each image must have3 seeds')
        collapsed.append(dict(file=n,group=rr[0]['group'],disease=rr[0]['disease'],
            **{k:float(np.mean([r[k] for r in rr])) for k in keys}))
    summaries={}
    for group in ('all','good','bad'):
        selected=[r for r in collapsed if group=='all' or r['group']==group]
        summaries[group]={'n_images':len(selected),'mean':{k:float(np.mean([r[k] for r in selected])) for k in keys},
            'median':{k:float(np.median([r[k] for r in selected])) for k in keys}}
    rng=np.random.default_rng(20261127)
    effects={}
    for key in keys:
        groups={}
        for group in ('good','bad'):
            a=np.array([r[key] for r in collapsed if r['group']==group])
            indices=rng.integers(0,len(a),(2000,len(a)))
            groups[group]=a[indices].mean(axis=1)
        difference=groups['bad']-groups['good']
        effects[key]={'bad_minus_good':summaries['bad']['mean'][key]-summaries['good']['mean'][key],
            'descriptive_image_bootstrap_95':np.quantile(difference,[.025,.975]).tolist()}
    stratified=[]
    for disease in sorted({r['disease'] for r in rows}):
        for group in ('good','bad'):
            selected=[r for r in collapsed if r['disease']==disease and r['group']==group]
            if selected:stratified.append(dict(disease=disease,group=group,n_images=len(selected),
                **{k:float(np.mean([r[k] for r in selected])) for k in ('dice','fn_error_share','missed_run_share_ge8','order_excess_w8')}))
    per_seed=[]
    for seed in SEEDS:
        for group in ('good','bad'):
            selected=[r for r in rows if r['seed']==seed and r['group']==group]
            per_seed.append(dict(seed=seed,group=group,n_images=len(selected),
                **{k:float(np.mean([r[k] for r in selected])) for k in ('dice','precision','recall','missed_run_share_ge8','order_excess_w8')}))
    coverage={k:float(np.mean([r[k] for r in rows])) for k in
        ('branch_count','short_branches_lt8','branch_points','eligible_points_w8','skeleton_pixels','junction_pixels')}
    coverage['fraction_core_points_eligible_w8']=sum(r['eligible_points_w8'] for r in rows)/max(1,sum(r['branch_points'] for r in rows))
    return dict(groups=summaries,bad_minus_good=effects,disease_strata=stratified,per_seed=per_seed,
        graph_coverage=coverage,uncertainty='Exploratory image bootstrap after averaging three fixed seeds; no patient-independence or causal claim; no confirmatory p-values')

def main(output):
    import torch
    torch.set_num_threads(2)
    from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
    contract=load_frozen_contract(ROOT)
    require(len(contract.val_names)==120 and sum(any(contract.defects[n]) for n in contract.val_names)==28,'Frozen validation group counts')
    output=Path(output).resolve()
    require(output.is_relative_to(ROOT/'artifacts') and not output.exists(),'Fresh artifact child required')
    require(torch.cuda.is_available(),'CUDA unavailable')
    require(torch.cuda.mem_get_info()[0]>3*1024**3,'Less than3GB GPU memory free')
    registry_path=ROOT/'artifacts/quality_conditioning_v1/architecture_validation_v1/registry/REGISTRY.json'
    registry=read(registry_path)
    selected=[r for r in registry['records'] if r['arm']=='A2']
    require({r['seed'] for r in selected}==set(SEEDS),'A2 registry seeds differ')
    original=read(ROOT/'operations/architecture_evaluation_v1/MANIFEST.json')['source_files']
    protected=dict(original)
    protected[str(registry_path)]=sha(registry_path)
    for record in selected:
        protected.update(record['source_files'])
        protected[record['best_checkpoint']]=record['best_sha256']
        run=Path(record['run'])
        for rel in ['config.yaml','run_identity.json','training_summary.json','val_metrics.csv','optimizer_steps.csv','FIVES/CE_DiceLoss/resume.json']:
            p=run/rel;protected[str(p)]=sha(p)
        protected[str(run/'config.yaml')]=record['config_sha256']
    for path,expected in protected.items():require(sha(path)==expected,'Changed protected input: '+path)
    output.mkdir(parents=True)
    selfcheck=synthetic_checks()
    plan={'created_local_date':'2026-11-27','status':'FROZEN_BEFORE_NEW_VALIDATION_PIXEL_ANALYSIS',
        'seeds':list(SEEDS),'arm':'A2','architecture':'UnetPlusPlus/ResNet34',
        'partition':'frozen split55 validation120 only; no test or fit inference',
        'primary_window_points':8,'sensitivity_windows':list(WS),'rho':RHO,
        'permutations_within_each_branch':PERMUTATIONS,'probability':'round(sigmoid*255) uint8; prediction>=128',
        'graph':'Zhang skeleton,8-neighbor;remove original degree>=3 junction pixels;order maximal residual paths;cycles circular',
        'endpoints':'FN/FP,centerline missed run lengths,within-branch error-order permutation excess;not performance evaluation of a new loss',
        'inference':'CUDA autocast,batch4,eval,inference_mode;no optimizer/no backward',
        'test_exposure':'Earlier FIVES/HRF outcomes already seen;this is exploratory validation diagnosis',
        'source_sha256':sha(__file__),'protected_before':protected,'synthetic_checks':selfcheck}
    write(output/'PLAN.json',plan)
    print('PREFLIGHT_PASS',len(protected),'protected files;',selfcheck,flush=True)
    metadata={r['file']:r for r in csv_read(ROOT/'data/quality.csv') if r['split']=='train'}
    manifest={r['file']:r for r in csv_read(ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv')}
    names=sorted(contract.val_names);inputs=[];gts=[];graphs=[];input_hashes={}
    for name in names:
        pi=ROOT/'data/FIVES/train/Original'/name;pg=ROOT/'data/FIVES/train/Ground truth'/name
        for p,key in [(pi,'image_sha256'),(pg,'mask_sha256')]:
            require(sha(p)==manifest[name][key],'Changed frozen image/GT')
            input_hashes[str(p)]=manifest[name][key]
        image=cv2.imread(str(pi),cv2.IMREAD_COLOR);rawgt=cv2.imread(str(pg),cv2.IMREAD_GRAYSCALE)
        require(image is not None and rawgt is not None,'Unreadable input')
        rgb=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),(512,512),interpolation=cv2.INTER_NEAREST)
        gt=cv2.resize(rawgt,(512,512),interpolation=cv2.INTER_NEAREST)>127
        inputs.append(np.transpose(rgb.astype(np.float32)/255,(2,0,1)))
        gts.append(gt);graphs.append(masks_to_paths(gt))
    write(output/'INPUTS.json',dict(files=input_hashes,validation_names=names,
        quality_sha256=sha(ROOT/'data/quality.csv'),split_sha256=sha(ROOT/'data/splits/A_raw_seed23_split55/split.json')))
    from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
    allrows=[];receipt=[]
    started=time.monotonic()
    for seed in SEEDS:
        record=next(r for r in selected if r['seed']==seed)
        state=torch.load(record['best_checkpoint'],map_location='cpu',weights_only=False,mmap=True)
        model=QualityUnetPlusPlus('A2')
        model.load_state_dict(state['state_dict'],strict=True)
        ck_epoch=int(state['epoch'])
        require(ck_epoch==record['best_epoch'],'Checkpoint epoch differs')
        model=model.to('cuda').eval()
        require(not model.training and all(not m.training for m in model.modules()),'Model not eval')
        del state;gc.collect()
        t=time.monotonic();probabilities=[]
        with torch.inference_mode():
            for index in range(0,len(inputs),4):
                batch=torch.from_numpy(np.stack(inputs[index:index+4])).to('cuda')
                with torch.autocast(device_type='cuda',enabled=True):
                    prob=model(batch).sigmoid()
                a=prob.float().cpu().numpy()[:,0]
                require(np.isfinite(a).all() and a.min()>=0 and a.max()<=1,'Invalid probabilities')
                probabilities.extend(np.rint(a*255).astype(np.uint8))
        predpath=output/f'validation_probabilities_seed{seed}.npz'
        with predpath.open('xb') as f:np.savez_compressed(f,files=np.array(names),probabilities=np.stack(probabilities))
        receipt.append(dict(seed=seed,best_epoch=ck_epoch,checkpoint=record['best_checkpoint'],
            checkpoint_sha256=record['best_sha256'],prediction_sha256=sha(predpath),
            n_images=len(probabilities),inference_seconds=time.monotonic()-t))
        del model;gc.collect();torch.cuda.empty_cache()
        print('VALIDATION_INFERENCE_COMPLETE',seed,len(probabilities),flush=True)
        for index,(name,gt,graph,prob) in enumerate(zip(names,gts,graphs,probabilities)):
            row=diagnose(prob,gt,graph,seed,name)
            row.update(group='bad' if any(contract.defects[name]) else 'good',disease=metadata[name]['disease'])
            allrows.append(row)
        print('DIAGNOSTIC_COMPLETE',seed,flush=True)
    csv_write(output/'per_image.csv',allrows)
    summary=summarize(allrows)
    summary.update(status='COMPLETE',inference=receipt,synthetic_checks=selfcheck,
        elapsed_seconds=time.monotonic()-started)
    for p,expected in {**protected,**input_hashes}.items():require(sha(p)==expected,'Protected input changed during diagnosis: '+p)
    summary['protected_inputs_unchanged']=len(protected)+len(input_hashes)
    write(output/'RESULTS.json',summary)
    print(json.dumps({'status':'COMPLETE','output':str(output),'groups':summary['groups'],
        'graph_coverage':summary['graph_coverage'],'elapsed_seconds':summary['elapsed_seconds']},ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:print(json.dumps(synthetic_checks()))
    else:
        require(args.output is not None,'Output required')
        main(args.output)
