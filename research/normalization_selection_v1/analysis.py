"""Validation-only comparison of all six preplanned models; no new inference or test access."""
import csv,json,math
from pathlib import Path
import numpy as np
from research.normalization_selection_v1.common import ROOT,HERE,ART,OPS,read,sha,verify_files
from research.normalization_selection_v1.state import atomic_json

def finish():
    matrix=read(HERE/'prepared/MATRIX.json');records=[r for r in matrix['records'] if r['kind']=='full'];inputs={};runs=[];allrows=[]
    for rec in records:
        run=Path(rec['run']);s=read(run/'training_summary.json');selected=read(run/'selected_validation.json')
        if s['status']!='NORMAL_COMPLETION' or s['last_epoch']!=70 or s['optimizer_totals']['attempts']!=8400:raise ValueError('Incomplete comparison matrix')
        folder=run/'FIVES/CE_DiceLoss';pointer=read(folder/'resume.json')
        for role,alias in [('best','checkpoint-best.pth'),('last','checkpoint-epoch70.pth')]:
            journal=folder/pointer[role]['file'];expected=pointer[role]['sha256']
            if sha(journal)!=expected or sha(folder/alias)!=expected:raise ValueError('Checkpoint/journal/alias mismatch')
        if selected['epoch']!=s['best_epoch'] or len(selected['images'])!=120:raise ValueError('Selected validation record differs')
        actual=math.fsum(r['dice'] for r in sorted(selected['images'],key=lambda x:x['file']))/120
        if actual!=s['best_validation_macro_dice']:raise ValueError('Selected macro average mismatch')
        for p in (run/'training_summary.json',run/'selected_validation.json',run/'val_metrics.csv',run/'optimizer_steps.csv'):inputs[str(p)]=sha(p)
        for row in selected['images']:allrows.append(dict(arm=rec['arm'],seed=rec['seed'],**row))
        runs.append(s)
    for seed in (23,42,7):
        pair=[r for r in runs if r['seed']==seed]
        for k in ('initialization_sha256','post_initialization_rng_sha256','traces'):
            if pair[0][k]!=pair[1][k]:raise ValueError('Within-seed initialization/data/geometry mismatch')
    summaries=[];effects=[]
    for group in ('all','bad','good'):
        pick=lambda row:group=='all' or row['bad']==(group=='bad')
        rr=[r for r in allrows if pick(r)];names=sorted({r['file'] for r in rr})
        for metric in ('dice','precision','recall'):
            values={}
            for arm in ('raw','imagenet'):
                perseed=[math.fsum(r[metric] for r in rr if r['arm']==arm and r['seed']==seed)/len(names) for seed in (23,42,7)]
                values[arm]=np.array([np.mean([r[metric] for r in rr if r['arm']==arm and r['file']==n]) for n in names])
                summaries.append(dict(group=group,metric=metric,arm=arm,images=len(names),mean=float(values[arm].mean()),seed_means=perseed,seed_SD=float(np.std(perseed,ddof=1))))
            delta=values['imagenet']-values['raw'];strata={}
            for i,name in enumerate(names):
                item=next(r for r in rr if r['file']==name);key=(name.rsplit('_',1)[1][0],item['bad']);strata.setdefault(key,[]).append(i)
            rng=np.random.default_rng(20261203);boots=np.zeros(10000)
            for ix in strata.values():
                ix=np.array(ix);boots+=delta[ix[rng.integers(0,len(ix),size=(10000,len(ix)))]].sum(1)/len(names)
            effects.append(dict(group=group,metric=metric,images=len(names),difference_imagenet_minus_raw=float(delta.mean()),conditional_95CI=np.quantile(boots,[.025,.975]).tolist(),seed_differences=[next(r['seed_means'][i] for r in summaries if r['group']==group and r['metric']==metric and r['arm']=='imagenet')-next(r['seed_means'][i] for r in summaries if r['group']==group and r['metric']==metric and r['arm']=='raw') for i in range(3)]))
    out=ART/'validation_comparison';out.mkdir(exist_ok=False)
    with (out/'per_image.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    atomic_json(out/'RESULTS.json',dict(status='COMPLETE_VALIDATION_ONLY',summaries=summaries,effects=effects,runs=[{k:s[k] for k in ('arm','seed','best_epoch','best_validation_macro_dice','optimizer_totals','elapsed_seconds')} for s in runs],
        interpretation='Exploratory validation comparison; best epochs were selected using this same validation set. CI is conditional on the six fitted models; not an independent test, patient-level or future-seed interval.',
        no_official_test=True,no_HRF=True,no_TTA=True,no_new_inference=True,all_outcomes_retained=True,inputs=inputs))
    return dict(status='COMPLETE_VALIDATION_ONLY',report=str(out/'RESULTS.json'),effects=effects)
