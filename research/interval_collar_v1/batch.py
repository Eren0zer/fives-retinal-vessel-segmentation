"""Explicitly notified two-run stage only; no retries, resume, or seed expansion."""
from pathlib import Path
import sys,json,hashlib,os,subprocess,time,ctypes,traceback
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OPS=ROOT/'operations/interval_collar_seed23_v1_2026-11-29'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def atomic(p,data):
 tmp=p.with_name(p.name+'.tmp')
 with tmp.open('w',encoding='utf-8') as f:json.dump(data,f,indent=2)
 os.replace(tmp,p)
def main(notice):
 notice=Path(notice).resolve();n=read(notice)
 assert notice.is_relative_to(OPS) and n['scope']=='two-interval-collar-arms-seed23-70epochs' and n['user_notified'] and n['message_text'] and n['created_utc']
 matrix=read(HERE/'prepared/MATRIX.json');ready=read(HERE/'READINESS.json')
 assert ready['status']=='PASS' and len(matrix['records'])==2 and all(r['seed']==23 for r in matrix['records'])
 assert {r['arm'] for r in matrix['records']}=={'coupled_interval_collar','decoupled_interval_collar'}
 for p,h in {**matrix['sources'],**ready['evidence_files']}.items():assert sha(p)==h,p
 for r in matrix['records']:assert sha(r['config'])==r['sha256'] and not Path(r['run']).exists()
 status=OPS/'STATUS.json';assert not status.exists()
 awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
 state=dict(state='RUNNING',started_utc=utc(),heartbeat_utc=utc(),controller_pid=os.getpid(),completed=[],
  new_full_runs=2,epochs_per_run=70,planned_attempts=16800,notice_sha256=sha(notice),
  idle_sleep_request_active=bool(awake),official_test_run=False,HRF_run=False,TTA=False,remaining_seeds_auto_execution=False)
 atomic(status,state)
 try:
  for r in matrix['records']:
   state.update(current_arm=r['arm'],current_seed=23,current_run=r['run'],current_committed_epoch=0,child_pid=None,heartbeat_utc=utc());atomic(status,state)
   log=OPS/(r['arm']+'_seed23.log')
   with log.open('x',encoding='utf-8') as f:
    child=subprocess.Popen([sys.executable,'-X','utf8','-u','-B',str(HERE/'entry.py'),'--execute','--config',r['config'],'--notice',str(notice)],
     cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    state.update(child_pid=child.pid,current_log=str(log));atomic(status,state)
    while child.poll() is None:
     pointer=Path(r['run'])/'FIVES/BranchObjective/resume.json'
     if pointer.exists():
      try:state['current_committed_epoch']=read(pointer)['last']['epoch']
      except (OSError,json.JSONDecodeError):pass
     state['heartbeat_utc']=utc();atomic(status,state);time.sleep(15)
   if child.returncode:raise RuntimeError(r['arm']+' exited '+str(child.returncode)+'; see '+str(log))
   summary=Path(r['run'])/'training_summary.json';s=read(summary);t=s['optimizer_totals']
   assert s['normal_exit']==0 and s['last_epoch']==70 and t['attempts']==8400 and t['successful_updates']+t['amp_skipped']==8400
   state['completed'].append(dict(arm=r['arm'],seed=23,run=r['run'],summary_sha256=sha(summary),
    best_epoch=s['best_epoch'],best_validation_F1=s['best_validation_F1'],optimizer_totals=t,best_sha256=s['best_sha256'],final_sha256=s['final_sha256']))
   state.update(current_committed_epoch=70,child_pid=None,heartbeat_utc=utc());atomic(status,state)
  state.update(state='TRAININGS_COMPLETE_PENDING_VALIDATION_GATE',completed_utc=utc(),heartbeat_utc=utc());atomic(status,state)
 except BaseException as error:
  state.update(state='FAILED',error=repr(error),traceback=traceback.format_exc(),heartbeat_utc=utc());atomic(status,state);raise
 finally:
  ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
  state['idle_sleep_request_active']=False;state['heartbeat_utc']=utc();atomic(status,state)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--notice',required=True);main(p.parse_args().notice)
