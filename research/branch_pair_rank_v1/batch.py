"""Detached standard-library controller; one ML process at a time; no auto retries."""
from pathlib import Path
import sys,json,os,subprocess,hashlib,time,ctypes,traceback
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OPS=ROOT/'operations/branch_pair_rank_v1_2026-11-29'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def atomic(p,r):
 tmp=p.with_name(p.name+'.tmp')
 with tmp.open('w',encoding='utf-8') as f:json.dump(r,f,indent=2)
 os.replace(tmp,p)
def main(notice):
 notice=Path(notice).resolve();n=read(notice)
 assert notice.is_relative_to(OPS) and n['scope']=='one-pair-rank-arm-three-seeds70epochs' and n['user_notified'] and n['user_continuous_run_authorized']
 matrix=read(HERE/'prepared/MATRIX.json');ready=read(HERE/'READINESS.json');assert ready['status']=='PASS'
 for p,h in {**matrix['sources'],**ready['evidence_files']}.items():assert sha(p)==h,p
 for record in matrix['records']:assert sha(record['config'])==record['sha256'] and not Path(record['run']).exists()
 status=OPS/'STATUS.json';assert not status.exists()
 awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
 state=dict(state='RUNNING',started_utc=utc(),heartbeat_utc=utc(),controller_pid=os.getpid(),completed=[],new_full_runs=3,reused_control_runs=15,epochs_per_run=70,
  planned_attempts=25200,notice_sha256=sha(notice),idle_sleep_request_active=bool(awake),official_test_run=False,HRF_run=False,TTA=False,target_finish_local='2026-11-29T08:00:00+03:00')
 atomic(status,state)
 try:
  for record in matrix['records']:
   state.update(current_seed=record['seed'],current_run=record['run'],current_committed_epoch=0,child_pid=None,heartbeat_utc=utc());atomic(status,state)
   log=OPS/f"pair_rank_seed{record['seed']}.log"
   with log.open('x',encoding='utf-8') as f:
    child=subprocess.Popen([sys.executable,'-X','utf8','-B',str(HERE/'entry.py'),'--execute','--config',record['config'],'--notice',str(notice)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    state.update(child_pid=child.pid,current_log=str(log));atomic(status,state)
    while child.poll() is None:
     pointer=Path(record['run'])/'FIVES/BranchObjective/resume.json'
     if pointer.exists():
      try:state['current_committed_epoch']=read(pointer)['last']['epoch']
      except (OSError,json.JSONDecodeError):pass
     state['heartbeat_utc']=utc();atomic(status,state);time.sleep(15)
   if child.returncode:raise RuntimeError(f"Pair rank seed{record['seed']} exited{child.returncode}; see{log}")
   s=read(Path(record['run'])/'training_summary.json');t=s['optimizer_totals']
   assert s['normal_exit']==0 and s['last_epoch']==70 and t['attempts']==8400 and t['successful_updates']+t['amp_skipped']==8400
   state['completed'].append(dict(seed=record['seed'],run=record['run'],summary_sha256=sha(Path(record['run'])/'training_summary.json'),best_epoch=s['best_epoch'],best_validation_F1=s['best_validation_F1'],optimizer_totals=t,best_sha256=s['best_sha256'],final_sha256=s['final_sha256']))
   state.update(current_committed_epoch=70,child_pid=None,heartbeat_utc=utc());atomic(status,state)
  state.update(state='EVALUATING_VALIDATION',heartbeat_utc=utc());atomic(status,state)
  log=OPS/'validation.log'
  with log.open('x',encoding='utf-8') as f:
   result=subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/'evaluate_validation.py')],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
  if result.returncode:raise RuntimeError('Validation comparison failed; see '+str(log))
  verified=read(ROOT/'artifacts/branch_pair_rank_validation_v1_2026-11-29/VERIFICATION.json');assert verified['status']=='PASS'
  state.update(state='COMPLETE',completed_utc=utc(),heartbeat_utc=utc(),validation_verification_sha256=sha(ROOT/'artifacts/branch_pair_rank_validation_v1_2026-11-29/VERIFICATION.json'));atomic(status,state)
 except BaseException as error:
  state.update(state='FAILED',error=repr(error),traceback=traceback.format_exc(),heartbeat_utc=utc());atomic(status,state);raise
 finally:
  ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
  state['idle_sleep_request_active']=False;state['heartbeat_utc']=utc();atomic(status,state)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--notice',required=True);main(p.parse_args().notice)
