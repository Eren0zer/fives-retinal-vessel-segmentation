"""Read-only validation of protected receipts and matched archived controls."""
from pathlib import Path
import sys,json,csv,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
from research.interval_collar_v1.cache import DEST,read,sha
from research.branch_interval_full_v2.training import verify_files
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
 started=time.monotonic()
 report=read(DEST/'OWNERSHIP_CHECKS.json');assert report['status']=='PASS'
 protected=read(ROOT/'artifacts/validation_error_localization_v1_2026-11-29/INPUTS.json')['protected_before']
 verify_files(protected)
 sources=read(ROOT/'research/branch_interval_full_v2/prepared/MATRIX.json')['sources']
 sources.update(read(ROOT/'research/branch_pair_rank_v1/prepared/MATRIX.json')['sources'])
 verify_files(sources)
 baseline=read(ROOT/'research/branch_interval_full_v2/prepared/BASELINE_BINDING.json')
 records=[dict(run=r['run'],best_sha256=r['best_sha256'],final_sha256=r['final_sha256'],checkpoint_subdir='FIVES/CE_DiceLoss') for r in baseline]
 for operation in ('branch_interval_full_v2_2026-11-28','branch_pair_rank_v1_2026-11-29'):
  state=read(ROOT/'operations'/operation/'STATUS.json');assert state['state']=='COMPLETE'
  for r in state['completed']:
   run=Path(r['run']);assert sha(run/'training_summary.json')==r['summary_sha256']
   records.append(dict(run=r['run'],best_sha256=r['best_sha256'],final_sha256=r['final_sha256'],checkpoint_subdir='FIVES/BranchObjective'))
 assert len(records)==18
 checked=[]
 for r in records:
  run=Path(r['run']);checkpoint=run/r['checkpoint_subdir'];pointer=read(checkpoint/'resume.json')
  assert pointer['last']['epoch']==70
  for key,expected,alias in [('best',r['best_sha256'],'checkpoint-best.pth'),('last',r['final_sha256'],'checkpoint-epoch70.pth')]:
   assert pointer[key]['sha256']==expected and sha(checkpoint/pointer[key]['file'])==expected
   assert sha(checkpoint/alias)==expected
  for name in ('val_metrics.csv','optimizer_steps.csv'):
   data=rows(run/name);assert [int(x['epoch']) for x in data]==list(range(1,71))
   if name=='optimizer_steps.csv':
    assert all(int(x['planned_attempts'])==int(x['attempts'])==120 and
     int(x['successful_updates'])+int(x['amp_skipped'])==120 for x in data)
    assert sum(int(x['attempts']) for x in data)==8400
  checked.append(dict(run=str(run),best_sha256=r['best_sha256'],final_sha256=r['final_sha256']))
 # Enforce that all prerequisite receipts are still valid and source hashes match.
 evidence={}
 for name in ('MATH_CHECKS.json','GEOMETRY_CHECKS.json','OWNERSHIP_CHECKS.json','LOADER_CHECKS.json','RESOURCE_CHECKS.json','ADAPTER_CHECKS_v2.json'):
  p=DEST/name;d=read(p);assert d['status']=='PASS';evidence[str(p)]=sha(p)
  if 'source_files' in d:verify_files(d['source_files'])
 result=dict(status='PASS',protected_receipts_and_GT_files_unchanged=len(protected),bound_old_sources_unchanged=len(sources),
  matched_archived_runs=18,best_and_final_checkpoints_and_aliases_verified=36,all_archived_CSVs_70sequential_epochs=True,
  evidence_files=evidence,archived_controls=checked,new_training_epochs=0,new_FIVES_optimizer_steps=0,
  elapsed_seconds=time.monotonic()-started)
 with (DEST/'PROTECTED_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
 print(json.dumps({k:v for k,v in result.items() if k not in ('evidence_files','archived_controls')}))
if __name__=='__main__':main()
