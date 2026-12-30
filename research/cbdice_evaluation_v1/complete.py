"""Finish the authorized evaluation with serial audit and report; no training."""
from pathlib import Path
import sys,json,time,subprocess,ctypes
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/cbdice_evaluation_v1_2026-12-01'
OPS=ROOT/'operations/cbdice_evaluation_v1_2026-12-01'
def stage(value,**extra):
 p=OPS/'COMPLETION_STATUS.json';tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(dict(stage=value,**extra),indent=2),encoding='utf-8');tmp.replace(p)
def main():
 start=time.monotonic();stage('WAITING_FOR_EVALUATION')
 while time.monotonic()-start<3600:
  try:s=json.loads((OUT/'STATUS.json').read_text())
  except (FileNotFoundError,json.JSONDecodeError):time.sleep(5);continue
  if s['stage']=='FAILED':raise RuntimeError('Evaluation failed:'+s.get('error','unknown'))
  if s['stage']=='COMPLETE_PENDING_INDEPENDENT_AUDIT':break
  time.sleep(5)
 else:raise TimeoutError('Evaluation has not reached audit within one hour')
 for name in ('audit','finalize'):
  stage('RUNNING_'+name.upper())
  with (OPS/(name+'.stdout.log')).open('x',encoding='utf-8') as out,(OPS/(name+'.stderr.log')).open('x',encoding='utf-8') as err:
   proc=subprocess.run([sys.executable,'-B','-m','research.cbdice_evaluation_v1.'+name],cwd=ROOT,stdout=out,stderr=err)
  if proc.returncode:raise RuntimeError(name+' failed, exit='+str(proc.returncode))
 stage('VERIFIED_COMPLETE',elapsed_seconds=time.monotonic()-start)
if __name__=='__main__':
 try:
  ctypes.windll.kernel32.SetThreadExecutionState(0x80000001);main()
 except Exception as error:
  stage('FAILED',error=repr(error));raise
 finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
