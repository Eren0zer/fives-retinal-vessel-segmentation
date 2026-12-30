"""Wait for this exact training series, then validation/audit. Never retry/resume."""
from pathlib import Path
import json,hashlib,sys,subprocess,os,time,ctypes,traceback
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OPS=ROOT/'operations/cross_section_training_v1_2026-12-02'
OUT=ROOT/'artifacts/cross_section_validation_v1_2026-12-02'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def next_action(s,expected_notice):
 if s.get('notice_sha256')!=expected_notice:raise ValueError('Training notice binding changed')
 if s['state']=='FAILED':raise RuntimeError('Training failed:'+s.get('error','unknown'))
 if s['state']=='RUNNING':return 'WAIT'
 if s['state']=='TRAINING_COMPLETE_VALIDATION_COMPARISON_PENDING' and len(s['completed'])==9:return 'EVALUATE'
 raise ValueError('Unexpected series state')
def controller_alive(pid):
 k=ctypes.windll.kernel32
 k.OpenProcess.restype=ctypes.c_void_p
 k.GetExitCodeProcess.argtypes=(ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong))
 k.CloseHandle.argtypes=(ctypes.c_void_p,)
 handle=k.OpenProcess(0x1000,False,int(pid))
 if not handle:raise RuntimeError('Cannot verify training controller; possible stopped process')
 try:
  code=ctypes.c_ulong()
  if not k.GetExitCodeProcess(handle,ctypes.byref(code)):raise RuntimeError('Cannot query controller state')
  return code.value==259
 finally:k.CloseHandle(handle)
def main():
 binding=read(HERE/'WATCH_BINDING.json')
 for p,h in binding['sources'].items():
  if sha(p)!=h:raise ValueError('Changed evaluation source:'+p)
 status=OPS/'VALIDATION_PIPELINE.json'
 if status.exists() or OUT.exists():raise FileExistsError('Prior validation; no implicit retry')
 state=dict(state='WAITING_FOR_NINE_TRAININGS',watcher_pid=os.getpid(),started_utc=now(),heartbeat_utc=now(),official_test=False,HRF=False,TTA=False)
 def save():
  state['heartbeat_utc']=now();tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2),encoding='utf-8');os.replace(tmp,status)
 save()
 try:
  while True:
   training=read(OPS/'STATUS.json');action=next_action(training,binding['notice_sha256'])
   if action=='EVALUATE':break
   if not controller_alive(training['controller_pid']):raise RuntimeError('Training controller exited while status remained RUNNING; no retry started')
   save();time.sleep(60)
  ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
  for action in ('evaluate','audit'):
   for p,h in binding['sources'].items():
    if sha(p)!=h:raise ValueError('Changed evaluation source:'+p)
   log=OPS/('validation_'+action+'.log')
   env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
   with log.open('x',encoding='utf-8') as f:
    child=subprocess.Popen([sys.executable,'-X','utf8','-u','-B','-m','research.cross_section_validation_v1.'+action],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,env=env)
    state.update(state='RUNNING_'+action.upper(),child_pid=child.pid,current_log=str(log));save()
    while child.poll() is None:save();time.sleep(30)
   if child.returncode:raise RuntimeError(action+' failed exit'+str(child.returncode))
  final=read(OUT/'FINAL_VERIFICATION.json')
  if final['status']!='VERIFIED_COMPLETE':raise ValueError('Final verification incomplete')
  state.update(state='COMPLETE_VALIDATED',child_pid=None,finished_utc=now(),final_verification=str(OUT/'FINAL_VERIFICATION.json'),final_verification_sha256=sha(OUT/'FINAL_VERIFICATION.json'));save()
 except BaseException as e:
  state.update(state='FAILED',error=repr(e),traceback=traceback.format_exc());save();raise
 finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':main()
