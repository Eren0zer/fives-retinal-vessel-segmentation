"""Notified3-seed reference only; standard-library controller, no retries/resume."""
from pathlib import Path
import sys,json,os,subprocess,time,ctypes,traceback,hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OPS=ROOT/'operations/cbdice_reference_v1_2026-11-30'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def atomic(p,data):
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(data,indent=2),encoding='utf-8');os.replace(tmp,p)
def main(notice):
 p=Path(notice).resolve();n=read(p)
 assert p.is_relative_to(OPS) and n['user_notified'] and n['message_text'] and n['scope']=='cbdice-paper-reference-three-seeds70epochs'
 matrix=read(HERE/'prepared/MATRIX.json');ready=read(HERE/'READINESS.json')
 assert ready['status']=='PASS' and len(matrix['records'])==3 and {r['seed'] for r in matrix['records']}=={23,42,7}
 for p,h in {**matrix['sources'],**ready['evidence_files']}.items():assert sha(p)==h,p
 for r in matrix['records']:assert sha(r['config'])==r['sha256'] and not Path(r['run']).exists()
 assert not(OPS/'STATUS.json').exists()
 awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
 state=dict(state='RUNNING',started_utc=utc(),heartbeat_utc=utc(),controller_pid=os.getpid(),completed=[],
  new_runs=3,epochs_each=70,planned_attempts=25200,idle_sleep_request_active=bool(awake),official_test=False,HRF=False,TTA=False)
 atomic(OPS/'STATUS.json',state)
 try:
  for r in matrix['records']:
   log=OPS/f"cbdice_seed{r['seed']}.log"
   with log.open('x',encoding='utf-8') as f:
    child=subprocess.Popen([sys.executable,'-X','utf8','-u','-B',str(HERE/'entry.py'),'execute','--config',r['config'],'--notice',str(notice)],
     cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    state.update(current_seed=r['seed'],current_run=r['run'],current_committed_epoch=0,child_pid=child.pid,current_log=str(log));atomic(OPS/'STATUS.json',state)
    while child.poll() is None:
     pointer=Path(r['run'])/'FIVES/BranchObjective/resume.json'
     if pointer.exists():
      try:state['current_committed_epoch']=read(pointer)['last']['epoch']
      except (OSError,json.JSONDecodeError):pass
     state['heartbeat_utc']=utc();atomic(OPS/'STATUS.json',state);time.sleep(15)
   if child.returncode:raise RuntimeError('cbDice seed'+str(r['seed'])+' exited'+str(child.returncode))
   s=read(Path(r['run'])/'training_summary.json');t=s['optimizer_totals']
   assert s['normal_exit']==0 and s['last_epoch']==70 and t['attempts']==8400 and t['successful_updates']+t['amp_skipped']==8400
   state['completed'].append(dict(seed=r['seed'],run=r['run'],summary_sha256=sha(Path(r['run'])/'training_summary.json'),best_epoch=s['best_epoch'],
    best_validation_F1=s['best_validation_F1'],optimizer_totals=t,best_sha256=s['best_sha256'],final_sha256=s['final_sha256']))
   state.update(child_pid=None,current_committed_epoch=70,heartbeat_utc=utc());atomic(OPS/'STATUS.json',state)
  state.update(state='TRAININGS_COMPLETE_PENDING_VALIDATION',completed_utc=utc(),heartbeat_utc=utc());atomic(OPS/'STATUS.json',state)
 except BaseException as e:
  state.update(state='FAILED',error=repr(e),traceback=traceback.format_exc(),heartbeat_utc=utc());atomic(OPS/'STATUS.json',state);raise
 finally:
  ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
  state['idle_sleep_request_active']=False;atomic(OPS/'STATUS.json',state)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--notice',required=True);main(p.parse_args().notice)
