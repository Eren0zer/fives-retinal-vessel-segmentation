"""Sequential four-arm pilot controller; requires a prior user-notice receipt."""
from pathlib import Path
import sys,json,argparse,traceback
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
def main(notice):
 from research.branch_interval_v1.training import HERE,ARTIFACT,load_prepared,preflight,verify_notice,execute
 from research.branch_interval_v1.cache import read
 from utils.training_state import atomic_json
 binding=verify_notice(notice);matrix=read(HERE/'prepared/MATRIX.json')
 configs=[(r,load_prepared(r['config'])) for r in matrix['records']]
 for record,cfg in configs:preflight(cfg)
 status_path=ARTIFACT/'PILOT_BATCH_STATUS.json'
 if status_path.exists():raise ValueError('Batch status exists;no implicit restart/resume')
 state=dict(state='RUNNING',notice=binding,completed=[],planned_arms=4,epochs_per_arm=15,seed=23,
   planned_optimizer_attempts=7200,full70epoch=False,official_test=False)
 with status_path.open('x',encoding='utf-8') as f:json.dump(state,f,indent=2)
 anchor=None
 try:
  for record,cfg in configs:
   state['current_arm']=record['arm'];atomic_json(status_path,state)
   result=execute(record['config'],notice)
   if anchor is None:anchor=result
   else:
    for key in ('initialization_sha256','post_initialization_rng_sha256','traces'):
     if result[key]!=anchor[key]:raise RuntimeError('Pairing failed:'+key)
   totals=result['optimizer_totals']
   if totals['attempts']!=1800 or totals['successful_updates']+totals['amp_skipped']!=1800:raise RuntimeError('Counter mismatch')
   state['completed'].append(dict(arm=record['arm'],run=record['run'],result=result))
   atomic_json(status_path,state)
  state['state']='COMPLETE';state['current_arm']=None;atomic_json(status_path,state)
  print(json.dumps({'state':'COMPLETE','completed_arms':len(state['completed']),'full70epoch':False}))
 except BaseException as error:
  state['state']='FAILED';state['error']=repr(error);state['traceback']=traceback.format_exc();atomic_json(status_path,state)
  raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--notice',type=Path,required=True);main(p.parse_args().notice)
