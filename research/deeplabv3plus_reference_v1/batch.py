"""Explicitly authorized three-seed training then validation and independent audit."""
from pathlib import Path
import sys,json,time,os,ctypes,subprocess,traceback,hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OPS=ROOT/'operations/deeplabv3plus_preparation_v1_2026-12-01'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def atomic(state):
 tmp=OPS/'STATUS.tmp';tmp.write_text(json.dumps(state,indent=2),encoding='utf-8');os.replace(tmp,OPS/'STATUS.json')
def main(notice):
 n=read(notice);assert n['user_notified'] and n['user_continuous_run_authorized'] and n['scope']=='deeplabv3plus-three-seeds70epochs-and-validation'
 matrix=read(HERE/'prepared/MATRIX.json');ready=read(HERE/'READINESS.json');assert ready['status']=='PASS'
 for p,h in {**matrix['sources'],**ready['evidence_files']}.items():assert sha(p)==h,p
 for r in matrix['records']:assert sha(r['config'])==r['sha256'] and not Path(r['run']).exists()
 assert not(OPS/'STATUS.json').exists()
 awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
 state=dict(state='RUNNING',started_utc=now(),heartbeat_utc=now(),controller_pid=os.getpid(),completed=[],new_runs=3,epochs_each=70,planned_attempts=25200,validation_automatic=True,independent_audit_automatic=True,idle_sleep_request_active=bool(awake),official_test=False,HRF=False,TTA=False)
 atomic(state)
 try:
  for r in matrix['records']:
   log=OPS/f"deeplab_seed{r['seed']}.log"
   with log.open('x',encoding='utf-8') as f:
    child=subprocess.Popen([sys.executable,'-X','utf8','-u','-B',str(HERE/'entry.py'),'execute','--config',r['config'],'--notice',str(notice)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    state.update(current_seed=r['seed'],current_run=r['run'],current_committed_epoch=0,child_pid=child.pid,current_log=str(log));atomic(state)
    while child.poll() is None:
     pointer=Path(r['run'])/'FIVES/CE_DiceLoss/resume.json'
     if pointer.exists():
      try:state['current_committed_epoch']=read(pointer)['last']['epoch']
      except (OSError,json.JSONDecodeError):pass
     state['heartbeat_utc']=now();atomic(state);time.sleep(15)
   if child.returncode:raise RuntimeError('Seed'+str(r['seed'])+' exited'+str(child.returncode))
   s=read(Path(r['run'])/'training_summary.json');t=s['optimizer_totals']
   assert s['normal_exit']==0 and s['last_epoch']==70 and t['attempts']==8400 and t['successful_updates']+t['amp_skipped']==8400
   state['completed'].append(dict(seed=r['seed'],run=r['run'],summary_sha256=sha(Path(r['run'])/'training_summary.json'),best_epoch=s['best_epoch'],best_validation_F1=s['best_validation_F1'],optimizer_totals=t,best_sha256=s['best_sha256'],final_sha256=s['final_sha256']))
   state.update(child_pid=None,current_committed_epoch=70,heartbeat_utc=now());atomic(state)
  state.update(state='TRAININGS_COMPLETE_PENDING_VALIDATION',completed_utc=now());atomic(state)
  for action in ('evaluate','audit'):
   with (OPS/(action+'.log')).open('x',encoding='utf-8') as f:
    child=subprocess.Popen([sys.executable,'-X','utf8','-u','-B','-m','research.deeplabv3plus_reference_v1.'+action],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    state.update(current_stage=action,child_pid=child.pid,current_log=str(OPS/(action+'.log')));atomic(state)
    while child.poll() is None:state['heartbeat_utc']=now();atomic(state);time.sleep(15)
   if child.returncode:raise RuntimeError(action+' failed exit'+str(child.returncode))
  final=ROOT/'artifacts/deeplabv3plus_validation_v1_2026-12-01/FINAL_VERIFICATION.json'
  assert read(final)['status']=='VERIFIED_COMPLETE'
  state.update(state='COMPLETE_VALIDATED',finished_utc=now(),heartbeat_utc=now(),child_pid=None,final_verification=str(final),final_verification_sha256=sha(final));atomic(state)
 except BaseException as e:
  state.update(state='FAILED',error=repr(e),traceback=traceback.format_exc(),heartbeat_utc=now());atomic(state);raise
 finally:
  ctypes.windll.kernel32.SetThreadExecutionState(0x80000000);state['idle_sleep_request_active']=False;atomic(state)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--notice',required=True);main(p.parse_args().notice)
