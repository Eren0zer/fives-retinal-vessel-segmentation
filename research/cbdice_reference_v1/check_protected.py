"""Protected records and three-seed original initialization verification; no optimizer."""
from pathlib import Path
import sys,json,gc
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import torch
from munch import Munch
from research.cbdice_reference_v1.training import HERE,DEST,read,initialized_model
from research.cbdice_reference_v1.official import sha
def main():
 torch.set_num_threads(2)
 previous=ROOT/'artifacts/six_loss_three_seed_validation_v1_2026-11-30'
 assert read(previous/'FINAL_VERIFICATION.json')['status']=='VERIFIED_COMPLETE'
 protected=read(previous/'INPUTS.json')['protected_before']
 for p,h in protected.items():assert sha(p)==h,p
 init=[]
 for seed in (23,42,7):
  cfg=Munch.fromDict(read(ROOT/'research/branch_interval_full_v2/prepared'/f'clce_seed{seed}.json'))
  model,h,rng=initialized_model(cfg);init.append(dict(seed=seed,initialization_sha256=h,post_initialization_rng_sha256=rng))
  del model;gc.collect()
 sources={str(p):sha(p) for p in HERE.glob('*.py')}
 for p in (HERE/'vendor').rglob('*'):
  if p.is_file():sources[str(p)]=sha(p)
 report=dict(status='PASS',previous_protected_records_unchanged=len(protected),seed_initializations=init,
  environment_packages_installed=0,new_training_runs=0,optimizer_steps=0,source_files=sources)
 with (DEST/'PROTECTED_AND_INITIALIZATION_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
 print(json.dumps({k:v for k,v in report.items() if k!='source_files'}),flush=True)
if __name__=='__main__':main()
