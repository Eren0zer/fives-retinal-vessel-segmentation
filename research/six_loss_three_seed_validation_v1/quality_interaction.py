"""Exploratory quality interaction from existing metrics; no image/model access."""
from pathlib import Path
import sys,json,csv,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from research.final_eval_v1.statistics import bootstrap_cells,combine_cells
OUT=ROOT/'artifacts/six_loss_three_seed_validation_v1_2026-11-30'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 result=json.loads((OUT/'RESULTS.json').read_text(encoding='utf-8'));arms=result['arms'];seeds=result['seeds']
 data=list(csv.DictReader((OUT/'per_image.csv').open(encoding='utf-8-sig',newline='')))
 names=sorted({r['file'] for r in data});ix={(r['arm'],int(r['seed']),r['file']):r for r in data}
 metrics=('dice','precision','thin_skeleton_recall')
 values=np.array([[[np.mean([float(ix[(a,s,n)][k]) for s in seeds]) for k in metrics] for a in arms] for n in names])
 meta={r['file']:r for r in data if r['arm']=='baseline' and int(r['seed'])==23}
 labels=np.array([meta[n]['disease']+'|'+('1' if meta[n]['group']=='bad' else '0') for n in names])
 ob,draw,sizes=bootstrap_cells(values.reshape(120,-1),labels,n=10000,seed=20261130,batch=128)
 good,good_draw=combine_cells(ob,draw,sizes,[k for k in sizes if k.endswith('|0')])
 bad,bad_draw=combine_cells(ob,draw,sizes,[k for k in sizes if k.endswith('|1')])
 point=(bad-good).reshape(6,3);samples=(bad_draw-good_draw).reshape(10000,6,3)
 effects=[]
 for i,arm in enumerate(arms[1:],1):
  for j,metric in enumerate(metrics):
   estimate=float(point[i,j]-point[0,j]);dist=samples[:,i,j]-samples[:,0,j]
   # Direct paired mean reconstruction.
   direct=[]
   for group in ('bad','good'):
    subset=[n for n in names if meta[n]['group']==group]
    direct.append(np.mean([np.mean([float(ix[(arm,s,n)][metric])-float(ix[('baseline',s,n)][metric]) for s in seeds]) for n in subset]))
   assert abs(estimate-float(direct[0]-direct[1]))<1e-12
   effects.append(dict(arm=arm,metric=metric,quantity='delta_bad_minus_delta_good',estimate=estimate,
    ci_low=float(np.quantile(dist,.025)),ci_high=float(np.quantile(dist,.975))))
 output=dict(status='PASS',analysis='Exploratory quality interaction; appended after primary three-seed table, not a confirmatory endpoint',
  n_images=120,seeds=seeds,bootstrap_replicates=10000,cell_counts=sizes,
  interpretation='Positive means method-baseline change is numerically larger in bad than good; quality is observational, no causal assertion.',
  sparse_group_warning='Only one low-quality N image; within-stratum bootstrap cannot estimate population variation for that cell.',
  effects=effects,new_training_runs=0,new_model_forward_passes=0,optimizer_steps=0,official_test=False,HRF=False,
  per_image_sha256=sha(OUT/'per_image.csv'),source_sha256=sha(__file__))
 with (OUT/'QUALITY_INTERACTION.json').open('x',encoding='utf-8') as f:json.dump(output,f,indent=2)
 print(json.dumps(dict(status='PASS',branch_interval=[e for e in effects if e['arm']=='branch_interval'],cell_counts=sizes)),flush=True)
if __name__=='__main__':main()
