"""Sequential child-process controller. Stops on errors; never silently resumes or restarts."""
from pathlib import Path
import argparse,json,subprocess,sys,os,time,traceback,hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OPS=ROOT/'operations/normalization_selection_v1_2026-12-03';ART=ROOT/'artifacts/normalization_selection_v1_2026-12-03'
PYTHON=ROOT/'.venv/Scripts/python.exe'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    temp=Path(str(p)+'.tmp');temp.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(temp,p)
def lock(path):
    import msvcrt
    f=path.open('a+b');f.seek(0,2)
    if not f.tell():f.write(b'0');f.flush()
    f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);return f

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--kind',choices=['resource_pilot','full'],required=True);parser.add_argument('--notice');a=parser.parse_args()
    OPS.mkdir(parents=True,exist_ok=True);handle=lock(OPS/(a.kind+'.lock'));matrix=read(HERE/'prepared/MATRIX.json')
    status=dict(kind=a.kind,pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),status='RUNNING',completed=[])
    try:
        for rec in [r for r in matrix['records'] if r['kind']==a.kind]:
            if sha(rec['config'])!=rec['sha256']:raise ValueError('Prepared config changed')
            if Path(rec['run']).exists():raise FileExistsError('Existing run requires explicit inspection; no implicit restart')
            status['current']={k:rec[k] for k in ('kind','arm','seed','run')};write(OPS/(a.kind+'_STATUS.json'),status)
            log=OPS/f'{a.kind}_{rec["arm"]}_s{rec["seed"]}.log'
            args=[str(PYTHON),'-X','utf8','-u','-B','-m','research.normalization_selection_v1.entry','run','--config',rec['config']]
            if a.notice:args+=['--notice',a.notice]
            with log.open('xb') as f:
                child=subprocess.Popen(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                status['child_pid']=child.pid;write(OPS/(a.kind+'_STATUS.json'),status);code=child.wait()
            if code:raise RuntimeError(f'Worker failed: {rec["arm"]}/{rec["seed"]}, exit {code}, log {log}')
            summary=read(Path(rec['run'])/'training_summary.json')
            if summary['status']!='NORMAL_COMPLETION':raise ValueError('Worker summary not normal')
            status['completed'].append(dict(arm=rec['arm'],seed=rec['seed'],summary=str(Path(rec['run'])/'training_summary.json'),elapsed_seconds=summary['elapsed_seconds']))
            write(OPS/(a.kind+'_STATUS.json'),status)
        if a.kind=='resource_pilot':
            pilots=[read(Path(x['summary'])) for x in status['completed']]
            for key in ('initialization_sha256','post_initialization_rng_sha256','traces'):
                if pilots[0][key]!=pilots[1][key]:raise ValueError('Pilot pairing mismatch')
            if any(p['optimizer_totals']['attempts']!=240 or p['last_epoch']!=2 for p in pilots):raise ValueError('Pilot budget incomplete')
            epochs=[sum(p['epoch_seconds'])/len(p['epoch_seconds']) for p in pilots]
            write(ART/'RESOURCE_READINESS.json',dict(status='PASS',technical_only=True,not_method_selection=True,pilots=status['completed'],pilot_epoch_seconds=epochs,
                estimated_full6_hours=[min(epochs)*420/3600,max(epochs)*420/3600],sources=matrix['sources'],matrix_sha256=sha(HERE/'prepared/MATRIX.json')))
        else:
            status['current']={'stage':'validation_comparison'};write(OPS/(a.kind+'_STATUS.json'),status)
            args=[str(PYTHON),'-X','utf8','-B','-m','research.normalization_selection_v1.entry','finish']
            with (OPS/'validation_comparison.log').open('xb') as f:result=subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            if result.returncode:raise RuntimeError('Post-training validation comparison failed')
            status['report']=str(ART/'validation_comparison/RESULTS.json')
        status.update(status='COMPLETE',completed_utc=datetime.now(timezone.utc).isoformat());status.pop('child_pid',None);write(OPS/(a.kind+'_STATUS.json'),status)
    except BaseException as e:
        status.update(status='FAILED',error=str(e),traceback=traceback.format_exc());write(OPS/(a.kind+'_STATUS.json'),status);raise
    finally:handle.close()
if __name__=='__main__':main()
