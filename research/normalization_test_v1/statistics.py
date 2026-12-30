"""Frozen prior image-paired statistics, parameterized for the two normalization arms."""
import numpy as np
from research.final_eval_v1.statistics import bootstrap_cells,combine_cells
from research.cbdice_evaluation_v1.evaluate import METRICS
ARMS=('raw','imagenet');SEEDS=(23,42,7);CONTRASTS=(('imagenet','raw'),)
def require(c,t):
 if not c:raise ValueError(t)

def statistics(data,cohort,dataset):
 names=sorted(x['file'] for x in cohort);meta={x['file']:x for x in cohort};n=len(names);na=len(ARMS);nm=len(METRICS)
 ix={(x['arm'],x['seed'],x['file']):x for x in data};require(len(data)==len(ix)==n*na*3,'Incomplete model-image matrix')
 values=np.array([[[[ix[a,s,name][k] for k in METRICS] for a in ARMS] for s in SEEDS] for name in names],float);require(np.isfinite(values).all(),'Nonfinite endpoint')
 means=values.mean(1);disease=np.array([meta[x]['disease'] for x in names]);external=dataset=='HRF'
 groups={'all':np.ones(n,bool)};labels=disease
 for d in sorted(set(disease)):groups[d]=disease==d
 if not external:
  bad=np.array([int(meta[x]['any_bad']) for x in names]);labels=np.array([d+'|'+str(q) for d,q in zip(disease,bad)])
  groups.update(bad=bad==1,good=bad==0)
  for d in ('A','D','G','N'):
   for q in (0,1):groups[d+'|'+str(q)]=(disease==d)&(bad==q)
  for k in ('IC','Blur','LC'):groups[k+'_defect']=np.array([int(meta[x][k])==0 for x in names])
 desc=[];effects=[];standardized=[];interaction=[]
 for group,mask in groups.items():
  count=int(mask.sum())
  if not count:continue
  ob,dr,sz=bootstrap_cells(means[mask].reshape(count,-1),labels[mask],n=10000,seed=20261201,batch=128)
  point,draw=combine_cells(ob,dr,sz);point=point.reshape(na,nm);draw=draw.reshape(10000,na,nm)
  for i,a in enumerate(ARMS):
   for j,k in enumerate(METRICS):
    sm=values[mask,:,i,j].mean(0);desc.append(dict(group=group,arm=a,metric=k,n_images=count,mean=float(point[i,j]),seed_means=sm.tolist(),seed_SD=float(sm.std(ddof=1))))
  for a,b in CONTRASTS:
   ia,ib=ARMS.index(a),ARMS.index(b)
   for j,k in enumerate(METRICS):
    sm=(values[mask,:,ia,j]-values[mask,:,ib,j]).mean(0);delta=draw[:,ia,j]-draw[:,ib,j]
    effects.append(dict(group=group,contrast=a+'-'+b,metric=k,n_images=count,estimate=float(point[ia,j]-point[ib,j]),ci_low=float(np.quantile(delta,.025)) if count>1 else None,ci_high=float(np.quantile(delta,.975)) if count>1 else None,seed_effects=sm.tolist(),seed_effect_SD=float(sm.std(ddof=1)),seeds_positive=int((sm>0).sum()),seeds_negative=int((sm<0).sum()),cell_counts=sz,sparse_cell_warning=min(sz.values())<10))
 if not external:
  ob,dr,sz=bootstrap_cells(means.reshape(n,-1),labels,n=10000,seed=20261201,batch=128)
  for q in (0,1):
   cells=[d+'|'+str(q) for d in ('A','D','G','N')]
   if not all(c in sz for c in cells):
    standardized.append(dict(quality=q,available=False,missing_cells=[c for c in cells if c not in sz]));continue
   pt,dd=combine_cells(ob,dr,sz,cells,equal=True);pt=pt.reshape(na,nm);dd=dd.reshape(10000,na,nm)
   for a,b in CONTRASTS:
    ia,ib=ARMS.index(a),ARMS.index(b)
    for k in ('dice','precision','cldice','thin_skeleton_recall'):
     j=METRICS.index(k);delta=dd[:,ia,j]-dd[:,ib,j]
     standardized.append(dict(quality=q,available=True,contrast=a+'-'+b,metric=k,estimate=float(pt[ia,j]-pt[ib,j]),ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)),cell_counts={c:sz[c] for c in cells}))
  qp={q:combine_cells(ob,dr,sz,[c for c in sz if c.endswith('|'+str(q))]) for q in (0,1)}
  pt=(qp[1][0]-qp[0][0]).reshape(na,nm);dd=(qp[1][1]-qp[0][1]).reshape(10000,na,nm)
  for a,b in CONTRASTS:
   ia,ib=ARMS.index(a),ARMS.index(b)
   for k in ('dice','precision','thin_skeleton_recall'):
    j=METRICS.index(k);delta=dd[:,ia,j]-dd[:,ib,j]
    interaction.append(dict(contrast=a+'-'+b,metric=k,quantity='delta_bad_minus_delta_good',estimate=float(pt[ia,j]-pt[ib,j]),ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975))))
 return dict(dataset=dataset,n_images=n,arms=list(ARMS),seeds=list(SEEDS),metrics=list(METRICS),descriptive=desc,effects=effects,disease_standardized=standardized,quality_interaction=interaction,
  exploratory=True,confirmatory_p_values=False,bootstrap_replicates=10000,bootstrap_seed=20261201,
  uncertainty='Paired images within disease x quality (FIVES) or disease (HRF); seed metrics averaged per image first. Conditional pointwise CIs; no future-seed/patient clustering/multiplicity coverage.')
