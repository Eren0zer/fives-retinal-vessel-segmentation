"""One predeclared validation-only comparison after all three full runs."""
from pathlib import Path
import sys,json,csv,gc,time,hashlib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np,cv2,torch
from research.branch_interval_validation_v1.evaluate import read,sha,rows,write,csvwrite,require,score,METRICS
from research.branch_interval_diagnostic_v1.diagnose import masks_to_paths
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
from research.final_eval_v1.statistics import bootstrap_cells,combine_cells
from utils.training_state import environment
OUT=ROOT/'artifacts/branch_pair_rank_validation_v1_2026-11-29'
OLD=ROOT/'artifacts/branch_interval_validation_v1_2026-11-28'
ARMS=('baseline','clce','scnp_joint','branch_point','branch_interval','pair_rank');SEEDS=(23,42,7)

def main():
 started=time.monotonic();require(not OUT.exists(),'Fresh evaluation required')
 oldverify=read(OLD/'VERIFICATION.json');require(sha(OLD/'per_image.csv')==oldverify['output_sha256']['per_image.csv'],'Previous validation table changed')
 allrows=rows(OLD/'per_image.csv');require(len(allrows)==1800,'Missing five controls')
 contract=load_frozen_contract(ROOT);names=sorted(contract.val_names)
 metadata={r['file']:r for r in rows(ROOT/'data/quality.csv') if r['split']=='train'}
 frozen={r['file']:r for r in rows(ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv')}
 protected={str(OLD/'per_image.csv'):sha(OLD/'per_image.csv'),str(OLD/'RESULTS.json'):sha(OLD/'RESULTS.json'),str(Path(__file__)):sha(__file__)}
 inputs=[];gts=[];graphs=[]
 for name in names:
  pi=ROOT/'data/FIVES/train/Original'/name;pg=ROOT/'data/FIVES/train/Ground truth'/name
  require(sha(pi)==frozen[name]['image_sha256'] and sha(pg)==frozen[name]['mask_sha256'],'Validation image/GT changed')
  protected[str(pi)]=frozen[name]['image_sha256'];protected[str(pg)]=frozen[name]['mask_sha256']
  rgb=cv2.resize(cv2.cvtColor(cv2.imread(str(pi)),cv2.COLOR_BGR2RGB),(512,512),interpolation=cv2.INTER_NEAREST)
  gt=cv2.resize(cv2.imread(str(pg),0),(512,512),interpolation=cv2.INTER_NEAREST)>127
  inputs.append(rgb.transpose(2,0,1).astype(np.float32)/255);gts.append(gt);graphs.append(masks_to_paths(gt))
 selected=[]
 for seed in SEEDS:
  r=ROOT/'runs/branch_pair_rank_v1/pair_rank'/f'seed{seed}';s=read(r/'training_summary.json');p=r/'FIVES/BranchObjective/checkpoint-best.pth'
  require(s['status']=='NORMAL_COMPLETION' and s['last_epoch']==70 and s['optimizer_totals']['attempts']==8400,'Incomplete new run')
  require(sha(p)==s['best_sha256'],'New best checkpoint changed')
  selected.append(dict(seed=seed,run=str(r),checkpoint=str(p),checkpoint_sha256=s['best_sha256'],best_epoch=s['best_epoch']))
  for f in [p,r/'config.yaml',r/'run_identity.json',r/'training_summary.json',r/'val_metrics.csv',r/'optimizer_steps.csv']:protected[str(f)]=sha(f)
 OUT.mkdir();(OUT/'predictions').mkdir();write(OUT/'PLAN.json',dict(scope='frozen validation120 only',new_training_runs=0,official_test=False,HRF=False,TTA=False,
   checkpoint_selection='Existing legacy best validation F1; no reselection',arms=list(ARMS),seeds=list(SEEDS),bootstrap_replicates=10000,bootstrap_seed=20261129,prior_test_exposure=True,
   incomplete_ablation='No independent paired BCE or geometry-free ranking trained; performance does not establish which subcomponent caused it'))
 write(OUT/'INPUTS.json',dict(names=names,protected_before=protected));write(OUT/'REGISTRY.json',selected)
 torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 runtime=environment('cuda');receipts=[]
 for r in selected:
  state=torch.load(r['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
  require(state['epoch']==r['best_epoch'],'Selected epoch differs')
  require(all(state['environment'][k]==runtime[k] for k in ('python','torch','numpy','packages')),'Dependencies changed')
  model=QualityUnetPlusPlus('A2');model.load_state_dict(state['state_dict'],strict=True);del state;model=model.cuda().eval();prob=[]
  with torch.inference_mode():
   for start in range(0,120,4):
    x=torch.from_numpy(np.stack(inputs[start:start+4])).cuda()
    with torch.autocast(device_type='cuda',enabled=True):p=model(x).sigmoid()
    a=p.float().cpu().numpy()[:,0];require(np.isfinite(a).all(),'Nonfinite probability');prob.extend(np.rint(a*255).astype(np.uint8))
  path=OUT/'predictions'/f"pair_rank_seed{r['seed']}.npz"
  with path.open('xb') as f:np.savez_compressed(f,files=np.array(names),probabilities=np.stack(prob))
  for name,pp,gt,graph in zip(names,prob,gts,graphs):
   allrows.append(dict(arm='pair_rank',seed=r['seed'],file=name,group='bad' if any(contract.defects[name]) else 'good',disease=metadata[name]['disease'],**score(pp,gt,graph)))
  receipts.append(dict(**r,prediction_path=str(path),prediction_sha256=sha(path)))
  del model,x,p;gc.collect();torch.cuda.empty_cache()
 csvwrite(OUT/'per_image.csv',allrows)
 idx={(r['arm'],int(r['seed']),r['file']):r for r in allrows};require(len(idx)==2160,'Expected120x3x6 unique rows')
 values=np.array([[[[float(idx[(a,s,n)][k]) for k in METRICS] for a in ARMS] for s in SEEDS] for n in names]);means=values.mean(1)
 disease=np.array([metadata[n]['disease'] for n in names]);bad=np.array([int(metadata[n]['any_bad']) for n in names]);labels=np.array([d+'|'+str(q) for d,q in zip(disease,bad)])
 groups={'all':np.ones(120,bool),'bad':bad==1,'good':bad==0}
 for d in ('A','D','G','N'):
  groups[d]=disease==d
  for q in (0,1):groups[d+'|'+str(q)]=(disease==d)&(bad==q)
 descriptions=[];effects=[]
 for group,mask in groups.items():
  n=int(mask.sum())
  if n==0:continue
  ob,dr,sz=bootstrap_cells(means[mask].reshape(n,-1),labels[mask],n=10000,seed=20261129);pt,draw=combine_cells(ob,dr,sz);pt=pt.reshape(6,-1);draw=draw.reshape(10000,6,-1)
  for j,k in enumerate(METRICS):
   for i,arm in enumerate(ARMS):
    sm=values[mask,:,i,j].mean(0)
    descriptions.append(dict(group=group,metric=k,arm=arm,n_images=n,mean=float(pt[i,j]),seed_means=sm.tolist(),seed_SD=float(sm.std(ddof=1))))
   for i,arm in enumerate(ARMS[:-1]):
    delta=draw[:,5,j]-draw[:,i,j];sm=(values[mask,:,5,j]-values[mask,:,i,j]).mean(0)
    effects.append(dict(group=group,metric=k,contrast='pair_rank-'+arm,n_images=n,estimate=float(pt[5,j]-pt[i,j]),
      ci_low=float(np.quantile(delta,.025)) if n>1 else None,ci_high=float(np.quantile(delta,.975)) if n>1 else None,seed_effects=sm.tolist(),cell_counts=sz,sparse_cell_warning=min(sz.values())<10))
 result=dict(status='COMPLETE',n_images=120,bad_images=28,good_images=92,n_models=18,new_validation_forward_passes=360,official_test_forward_passes=0,HRF_forward_passes=0,new_training_runs=0,tta=False,
   descriptive=descriptions,effects=effects,inference=receipts,confirmatory_p_values=False,
   uncertainty='Exploratory pointwise paired image CIs stratified disease x quality after averaging three fixed seed scores; no patient clustering or future-training uncertainty; prior test exposure.',
   remaining_ablation_gap='No independent paired BCE or geometry-free ranking full controls',elapsed_seconds=time.monotonic()-started)
 write(OUT/'RESULTS.json',result);csvwrite(OUT/'effects.csv',[{**r,'seed_effects':json.dumps(r['seed_effects']),'cell_counts':json.dumps(r['cell_counts'])} for r in effects])
 lines=['# Eşleştirilmiş skor sıralaması: validation sonuçları','','120 görüntü; 28 düşük,92 yüksek kalite. Üç seed; aynı sabit checkpoint seçimi. Yeni resmî test/HRF/TTA yok.','',
 '| Kol | Genel Dice (%) | Düşük kalite Dice (%) | Yüksek kalite Dice (%) | Düşük kalite precision (%) |','|---|---:|---:|---:|---:|']
 def mean(a,g,k):return next(x['mean'] for x in descriptions if x['arm']==a and x['group']==g and x['metric']==k)
 for arm in ARMS:lines.append('| '+arm+' | '+' | '.join(f'{100*mean(arm,g,k):.4f}' for g,k in [('all','dice'),('bad','dice'),('good','dice'),('bad','precision')])+' |')
 lines+=['','| Yeni kol eksi kontrol | Düşük kalite Dice farkı ve %95 koşullu GA (yüzde puan) |','|---|---:|']
 for arm in ARMS[:-1]:
  e=next(x for x in effects if x['group']=='bad' and x['metric']=='dice' and x['contrast']=='pair_rank-'+arm)
  lines.append(f"| {e['contrast']} | {100*e['estimate']:+.4f} [{100*e['ci_low']:+.4f},{100*e['ci_high']:+.4f}] |")
 lines+=['','Yalnız mevcut üç seed ve görüntü grubu için keşifsel karşılaştırma. Önceki test sonuçları geliştirmede görüldü. Genel pairing/ranking veya ortak logit kaymasına değişmezlik yeni değildir. Eşleştirme geometri/ranking/dal dengesinin ayrı katkıları için tam eşlenmiş ablasyon henüz yoktur. Bu tablo özgünlük, nedensellik veya klinik üstünlük kanıtı değildir.','']
 (OUT/'RAPOR.md').write_text('\n'.join(lines),encoding='utf-8')
 for p,h in protected.items():require(sha(p)==h,'Protected evaluation input changed: '+p)
 write(OUT/'VERIFICATION.json',dict(status='PASS',rows=2160,new_rows=360,protected_inputs_unchanged=True,protected_files=len(protected),official_test_forward_passes=0,HRF_forward_passes=0,
  independent_missed_run_checks=360,output_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()}))
 print(json.dumps(dict(status='COMPLETE',new_models=3,rows=2160,official_test=False,HRF=False,elapsed_seconds=time.monotonic()-started)))
if __name__=='__main__':main()
