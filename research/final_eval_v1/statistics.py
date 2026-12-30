"""Prespecified paired-image statistics; seed averaging never increases image n."""
import numpy as np
from .common import ARMS,SEEDS,PRIMARY,require,validate_metadata
DISEASES=('A','D','G','N')
def holm(p):
    p=np.asarray(p,float);require(p.shape==(4,) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Primary Holm family must contain exactly four valid p-values')
    order=np.argsort(p,kind='stable');out=np.empty(4);out[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(4,0,-1)));return out

def sign_flip(delta,n=100000,seed=0,batch=1024):
    delta=np.asarray(delta,float)
    if delta.ndim==1:delta=delta[:,None]
    require(delta.ndim==2 and len(delta)>0 and np.isfinite(delta).all() and type(n)is int and n>0,'Invalid paired deltas')
    # Columns share image signs. Seed vectors have already been reduced within each image.
    observed=np.abs(delta.mean(0));hits=np.zeros(delta.shape[1],dtype=np.int64);rng=np.random.default_rng(seed)
    tol=np.maximum(1e-15,observed*1e-12)
    for start in range(0,n,batch):
        signs=rng.integers(0,2,size=(min(batch,n-start),len(delta)),dtype=np.int8)*2-1
        perm=np.abs((signs@delta)/len(delta));hits+=(perm>=observed-tol).sum(0)
    return (hits+1)/(n+1)

def bootstrap_cells(values,labels,n=10000,seed=0,batch=1024):
    values=np.asarray(values,float);labels=np.asarray(labels)
    require(values.ndim==2 and len(values)==len(labels) and len(values)>0 and np.isfinite(values).all(),'Invalid paired bootstrap vectors')
    unique=sorted(set(labels.tolist()));means={};observed={};sizes={};rng=np.random.default_rng(seed)
    for label in unique:
        idx=np.flatnonzero(labels==label);cell=values[idx];sizes[label]=len(idx);observed[label]=cell.mean(0);draws=np.empty((n,values.shape[1]))
        for start in range(0,n,batch):
            ids=rng.integers(0,len(idx),size=(min(batch,n-start),len(idx)))
            draws[start:start+len(ids)]=cell[ids].mean(1)
        means[label]=draws
    return observed,means,sizes

def combine_cells(observed,draws,sizes,selected=None,equal=False):
    selected=list(sizes) if selected is None else list(selected)
    require(bool(selected) and all(k in sizes for k in selected),'Missing required cell')
    weights=np.ones(len(selected))/len(selected) if equal else np.array([sizes[k] for k in selected],float)/sum(sizes[k] for k in selected)
    point=sum(w*observed[k] for w,k in zip(weights,selected));sample=sum(w*draws[k] for w,k in zip(weights,selected))
    return point,sample

def ci(draws):return np.percentile(draws,[2.5,97.5],axis=0,method='linear')
def contrasts(names):
    index={a:i for i,a in enumerate(names)};out={}
    for arm in names:
        if arm=='A':continue
        v=np.zeros(len(names));v[index[arm]]=1;v[index['A']]=-1;out[arm+'-A']=v
    def vector(mapping):return np.array([mapping.get(a,0) for a in names],float)
    out.update(S=vector({'A':-.5,'E1':.5,'E2':-.5,'E3':.5}),U=vector({'A':-.5,'E1':-.5,'E2':.5,'E3':.5}),I=vector({'A':1,'E1':-1,'E2':-1,'E3':1}))
    return out

def analyze(metadata,values,*,arms=ARMS,n_boot=10000,n_perm=100000,confirmatory=True):
    validate_metadata(metadata);arms=tuple(arms);require(arms==ARMS or arms==ARMS+('F',),'Incomplete/unapproved arm set')
    values=np.asarray(values,float);require(values.shape==(len(metadata),3,len(arms),2) and np.isfinite(values).all() and ((values>=0)&(values<=1)).all(),'Require every image x exact three seeds x arms x two metrics, finite [0,1]')
    require([r['file'] for r in metadata]==sorted(r['file'] for r in metadata),'Input metadata order must be fixed')
    disease=np.array([r['disease'] for r in metadata]);bad=np.array([int(r['any_bad']) for r in metadata]);labels=np.array([f'{d}|{q}' for d,q in zip(disease,bad)])
    groups={'all':np.ones(len(bad),bool),'good':bad==0,'bad_any':bad==1}
    groups.update({k:np.array([int(r[k.split('_')[0]])==0 for r in metadata]) for k in ('IC_0','Blur_0','LC_0')})
    for d in DISEASES:
        groups[d]=disease==d
        for q in (0,1):groups[f'{d}|{q}']=(disease==d)&(bad==q)
    coeff=contrasts(arms);means=values.mean(1);descriptive=[];effects=[];gaps=[];standardized=[]
    for metric_id,metric in enumerate(('dice','cldice')):
        for group,mask in groups.items():
            n_images=int(mask.sum())
            if not n_images:
                for name in coeff:effects.append(dict(metric=metric,group=group,contrast=name,n_images=0,estimate=None,ci_low=None,ci_high=None,note='empty cell; no estimate'))
                continue
            obs,draw,sizes=bootstrap_cells(means[mask,:,metric_id],labels[mask],n=n_boot)
            point,samples=combine_cells(obs,draw,sizes);bounds=ci(samples);small=min(sizes.values())<10
            for j,arm in enumerate(arms):
                seed_values=values[mask,:,j,metric_id].mean(0)
                descriptive.append(dict(metric=metric,group=group,arm=arm,n_images=n_images,n_seeds=3,mean=float(point[j]),seed_means=seed_values.tolist(),seed_SD=float(seed_values.std(ddof=1)),ci_low=float(bounds[0,j]) if n_images>1 else None,ci_high=float(bounds[1,j]) if n_images>1 else None,sparse_cell_warning=small))
            for name,c in coeff.items():
                estimates=(values[mask,:,:,metric_id]@c).mean(0);distribution=samples@c;b=ci(distribution)
                effects.append(dict(metric=metric,group=group,contrast=name,n_images=n_images,estimate=float(point@c),ci_low=float(b[0]) if n_images>1 else None,ci_high=float(b[1]) if n_images>1 else None,seed_effects=estimates.tolist(),seed_effect_SD=float(estimates.std(ddof=1)),sparse_cell_warning=small,note='single image; bootstrap CI unavailable' if n_images==1 else 'pointwise conditional image CI'))
        # Shared quality*disease draws support paired gap and standardization contrasts.
        obs,draw,sizes=bootstrap_cells(means[:,:,metric_id],labels,n=n_boot)
        quality={}
        for q in (0,1):
            cells=[k for k in sizes if k.endswith('|'+str(q))]
            if cells:quality[q]=combine_cells(obs,draw,sizes,cells)
            required=[d+'|'+str(q) for d in DISEASES]
            available=all(k in sizes for k in required)
            for name,c in coeff.items():
                if available:
                    p,b=combine_cells(obs,draw,sizes,required,equal=True);bounds=ci(b@c)
                    seed_effects=np.mean([(values[(disease==d)&(bad==q),:,:,metric_id]@c).mean(0) for d in DISEASES],axis=0)
                    standardized.append(dict(metric=metric,quality=q,contrast=name,estimate=float(p@c),ci_low=float(bounds[0]),ci_high=float(bounds[1]),seed_effects=seed_effects.tolist(),seed_effect_SD=float(seed_effects.std(ddof=1)),sparse_cell_warning=min(sizes[k] for k in required)<10,note='secondary equal-disease target; conditional CI'))
                else:standardized.append(dict(metric=metric,quality=q,contrast=name,estimate=None,ci_low=None,ci_high=None,note='missing disease cell; no standardization'))
        if 0 in quality and 1 in quality:
            gp=quality[0][0]-quality[1][0];gd=quality[0][1]-quality[1][1];bounds=ci(gd)
            seed_gaps=values[bad==0,:,:,metric_id].mean(0)-values[bad==1,:,:,metric_id].mean(0)
            for j,arm in enumerate(arms):gaps.append(dict(metric=metric,quantity='good-minus-bad gap',arm=arm,estimate=float(gp[j]),ci_low=float(bounds[0,j]),ci_high=float(bounds[1,j]),seed_gaps=seed_gaps[:,j].tolist(),seed_SD=float(seed_gaps[:,j].std(ddof=1))))
            for name,c in coeff.items():
                b=ci(-(gd@c));gaps.append(dict(metric=metric,quantity='gap reduction delta_bad-minus-delta_good',contrast=name,estimate=float(-(gp@c)),ci_low=float(b[0]),ci_high=float(b[1]),seed_effects=(-(seed_gaps@c)).tolist(),seed_effect_SD=float((seed_gaps@c).std(ddof=1))))
            if all(d+'|'+str(q) in sizes for d in DISEASES for q in (0,1)):
                good=combine_cells(obs,draw,sizes,[d+'|0' for d in DISEASES],True);poor=combine_cells(obs,draw,sizes,[d+'|1' for d in DISEASES],True)
                for name,c in coeff.items():
                    b=ci((poor[1]-good[1])@c);standardized.append(dict(metric=metric,quality='gap_reduction',contrast=name,estimate=float((poor[0]-good[0])@c),ci_low=float(b[0]),ci_high=float(b[1]),note='secondary equal-disease gap reduction'))
    poor=bad==1;require(poor.any(),'No low-quality primary images')
    deltas=np.column_stack([means[poor,:,0]@coeff[a+'-A'] for a in PRIMARY])
    primary=[]
    raw=sign_flip(deltas,n=n_perm) if confirmatory else None
    adjusted=holm(raw) if confirmatory else None
    for j,arm in enumerate(PRIMARY if confirmatory else ()):
        row=next(r for r in effects if r['metric']=='dice' and r['group']=='bad_any' and r['contrast']==arm+'-A')
        primary.append(dict(**row,p_raw=float(raw[j]),p_holm=float(adjusted[j]),reject_at_05=bool(adjusted[j]<=.05)))
    return dict(primary=primary,descriptive=descriptive,effects=effects,quality_gaps=gaps,disease_standardized=standardized,unit='image; seed mean within image',n_images=len(metadata),seeds=list(SEEDS),n_boot=n_boot,n_perm=n_perm,extra_secondary_p_values=False,CI='pointwise; not simultaneous; conditional on these three fitted models')
