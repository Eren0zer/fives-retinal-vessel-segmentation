"""Sequential evaluation, independent audit and report; fail closed, no retry."""
from pathlib import Path
import sys,json,hashlib,os,time,ctypes,subprocess,traceback
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OPS=ROOT/'operations/cross_section_test_v2_2026-12-02'
OUT=ROOT/'artifacts/cross_section_test_v2_2026-12-02'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def main():
 binding=read(HERE/'BINDING.json')
 for p,h in binding['sources'].items():
  if sha(p)!=h:raise ValueError('Changed source:'+p)
 status=OPS/'STATUS.json'
 if status.exists() or OUT.exists():raise FileExistsError('Existing evaluation; no implicit retry')
 state=dict(state='RUNNING',controller_pid=os.getpid(),started_utc=now(),heartbeat_utc=now(),new_training_runs=0,optimizer_steps=0,official_test=True,HRF=True,TTA=False)
 def save():
  state['heartbeat_utc']=now();tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2),encoding='utf-8');os.replace(tmp,status)
 save();ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
 try:
  for action in ('evaluate','audit','finalize'):
   for p,h in binding['sources'].items():
    if sha(p)!=h:raise ValueError('Changed source:'+p)
   env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
   log=OPS/(action+'.log')
   with log.open('x',encoding='utf-8') as f:
    child=subprocess.Popen([sys.executable,'-X','utf8','-u','-B','-m','research.cross_section_test_v2.'+action],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,env=env)
    state.update(current_stage=action,child_pid=child.pid,current_log=str(log));save()
    while child.poll() is None:save();time.sleep(15)
   if child.returncode:raise RuntimeError(action+' exit'+str(child.returncode))
  final=read(OUT/'FINAL_VERIFICATION.json')
  if final['status']!='VERIFIED_COMPLETE':raise ValueError('Final verification incomplete')
  state.update(state='COMPLETE_VALIDATED',child_pid=None,finished_utc=now(),final_verification_sha256=sha(OUT/'FINAL_VERIFICATION.json'));save()
 except BaseException as e:
  state.update(state='FAILED',error=repr(e),traceback=traceback.format_exc());save();raise
 finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':main()
