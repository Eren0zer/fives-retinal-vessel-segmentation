"""Execute evaluation, independent audit and report sequentially; fail visibly on any stage."""
from pathlib import Path
from datetime import datetime,timezone
import subprocess,sys,json,os
ROOT=Path(__file__).resolve().parents[2];OPS=ROOT/'operations/normalization_test_v1_2026-12-04';OUT=ROOT/'artifacts/normalization_test_v1_2026-12-04'
def write(d):
 p=OPS/'PIPELINE_STATUS.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2),encoding='utf-8');os.replace(tmp,p)
def main():
 OPS.mkdir(exist_ok=True,parents=True);state=dict(status='RUNNING',started_utc=datetime.now(timezone.utc).isoformat(),new_training=False);write(state)
 try:
  for module in ('evaluate','audit','finalize'):
   state['stage']=module;write(state)
   with (OPS/(module+'.log')).open('xb') as f:
    child=subprocess.Popen([sys.executable,'-X','utf8','-u','-B','-m','research.normalization_test_v1.'+module],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    state['child_pid']=child.pid;write(state);code=child.wait()
   if code:raise RuntimeError(module+' stage failed with exit '+str(code))
  state.update(status='COMPLETE_VERIFIED',completed_utc=datetime.now(timezone.utc).isoformat(),report=str(OUT/'SUMMARY.json'));write(state)
 except BaseException as e:
  state.update(status='FAILED_STOPPED',error=str(e));write(state);raise
if __name__=='__main__':main()
