"""Stdlib-only durable controller;ML allocations stay in one child at a time."""
from pathlib import Path
import sys,json,hashlib,time,subprocess,os,ctypes,traceback
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OPS=ROOT/'operations/branch_interval_full_v2_2026-11-28'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def atomic(p,r):
 temporary=p.with_name(p.name+'.tmp')
 with temporary.open('w',encoding='utf-8') as f:json.dump(r,f,indent=2)
 os.replace(temporary,p)
def main(notice):
 notice=Path(notice).resolve();note=read(notice)
 assert notice.is_relative_to(OPS) and note['user_notified'] and note['user_continuous_run_authorized']
 assert note['scope']=='four-new-arms-three-seeds70epochs'
 matrix=read(HERE/'prepared/MATRIX.json');ready=read(HERE/'READINESS.json')
 assert ready['status']=='PASS'
 for p,s in matrix['sources'].items():assert sha(p)==s,p
 for p,s in ready['evidence_files'].items():assert sha(p)==s,p
 for record in matrix['records']:
  assert sha(record['config'])==record['sha256'] and not Path(record['run']).exists()
 status=OPS/'STATUS.json';assert not status.exists()
 awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
 state=dict(state='RUNNING',started_utc=utc(),heartbeat_utc=utc(),controller_pid=os.getpid(),
  completed=[],new_full_runs=12,reused_controls=3,epochs_per_run=70,
  total_planned_optimizer_attempts=100800,notice_sha256=sha(notice),
  idle_sleep_request_active=bool(awake),official_test_run=False)
 atomic(status,state)
 try:
  for record in matrix['records']:
   state.update(current_arm=record['arm'],current_seed=record['seed'],current_run=record['run'],
    current_committed_epoch=0,child_pid=None,heartbeat_utc=utc())
   atomic(status,state)
   log=OPS/f"{record['arm']}_seed{record['seed']}.log"
   with log.open('x',encoding='utf-8') as stream:
    child=subprocess.Popen([sys.executable,'-X','utf8','-B',str(HERE/'entry.py'),'--execute',
       '--config',record['config'],'--notice',str(notice)],cwd=ROOT,
       stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    state['child_pid']=child.pid;state['current_log']=str(log);atomic(status,state)
    while child.poll() is None:
     pointer=Path(record['run'])/'FIVES/BranchObjective/resume.json'
     if pointer.is_file():
      try:state['current_committed_epoch']=read(pointer)['last']['epoch']
      except (OSError,json.JSONDecodeError):pass
     state['heartbeat_utc']=utc();atomic(status,state);time.sleep(15)
   if child.returncode:raise RuntimeError(f"Run failed({child.returncode}):{record['arm']}/seed{record['seed']};see{log}")
   summary=read(Path(record['run'])/'training_summary.json');totals=summary['optimizer_totals']
   assert summary['last_epoch']==70 and summary['full70epoch'] and totals['attempts']==8400
   assert totals['successful_updates']+totals['amp_skipped']==8400
   state['completed'].append(dict(arm=record['arm'],seed=record['seed'],run=record['run'],
    summary_sha256=sha(Path(record['run'])/'training_summary.json'),
    best_epoch=summary['best_epoch'],best_validation_F1=summary['best_validation_F1'],
    optimizer_totals=totals,best_sha256=summary['best_sha256'],final_sha256=summary['final_sha256']))
   atomic(status,state)
  state.update(state='COMPLETE',completed_utc=utc(),heartbeat_utc=utc(),child_pid=None)
  atomic(status,state)
 except BaseException as e:
  state.update(state='FAILED',error=repr(e),traceback=traceback.format_exc(),heartbeat_utc=utc())
  atomic(status,state);raise
 finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--notice',type=Path,required=True);main(p.parse_args().notice)
