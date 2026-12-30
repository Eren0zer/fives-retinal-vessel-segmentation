"""Single-child sequential controller. Fail closed; no auto retry/resume/test."""
from pathlib import Path
import sys,json,os,subprocess,time,hashlib,ctypes,traceback
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OPS=ROOT/"operations/cross_section_training_v1_2026-12-02"
SCOPE="three-section-arms-three-seeds70epochs"

def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def atomic(p,value):
    temp=p.with_name(p.name+".tmp")
    with temp.open("w",encoding="utf-8") as f:json.dump(value,f,indent=2)
    os.replace(temp,p)
def sleep_request(active):
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if active else 0x80000000))

def main(notice):
    notice=Path(notice).resolve()
    if not notice.is_relative_to(OPS.resolve()):raise ValueError("Notice outside study operations")
    n=read(notice)
    if n.get("scope")!=SCOPE or n.get("user_notified") is not True or n.get("user_continuous_run_authorized") is not True:raise ValueError("Missing user execution notice")
    matrix=read(HERE/"prepared/MATRIX.json");ready=read(HERE/"READINESS.json")
    if ready["status"]!="READY_PENDING_LONG_RUN_NOTICE" or len(matrix["records"])!=9:raise ValueError("Study is not ready")
    for p,h in {**matrix["sources"],**ready["evidence_files"]}.items():
        if sha(p)!=h:raise ValueError("Changed study binding:"+p)
    for row in matrix["records"]:
        if sha(row["config"])!=row["sha256"] or Path(row["run"]).exists():raise ValueError("Changed config or existing run")
    status=OPS/"STATUS.json"
    if status.exists():raise FileExistsError("Prior controller status exists; no implicit retry")
    state=dict(state="RUNNING",started_utc=utc(),heartbeat_utc=utc(),controller_pid=os.getpid(),completed=[],
      planned_runs=9,epochs_per_run=70,planned_optimizer_attempts=75600,notice_sha256=sha(notice),
      official_test_run=False,HRF_run=False,TTA=False,idle_sleep_request_active=sleep_request(True))
    atomic(status,state)
    try:
        for row in matrix["records"]:
            state.update(current_arm=row["arm"],current_seed=row["seed"],current_run=row["run"],current_committed_epoch=0,heartbeat_utc=utc())
            atomic(status,state)
            log=OPS/f"{row['arm']}_s{row['seed']}.log"
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONHASHSEED=str(row["seed"]))
            with log.open("x",encoding="utf-8") as f:
                child=subprocess.Popen([sys.executable,"-X","utf8","-B",str(HERE/"entry.py"),"--execute","--config",row["config"],"--notice",str(notice)],
                  cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,env=env)
                state.update(child_pid=child.pid,current_log=str(log));atomic(status,state)
                while child.poll() is None:
                    ptr=Path(row["run"])/"FIVES/BranchObjective/resume.json"
                    if ptr.exists():
                        try:state["current_committed_epoch"]=read(ptr)["last"]["epoch"]
                        except (OSError,json.JSONDecodeError):pass
                    state["heartbeat_utc"]=utc();atomic(status,state);time.sleep(30)
            if child.returncode:raise RuntimeError(f"Study child failed ({child.returncode}): {log}")
            summary=read(Path(row["run"])/"training_summary.json");totals=summary["optimizer_totals"]
            if not (summary["normal_exit"]==0 and summary["last_epoch"]==70 and totals["attempts"]==8400 and totals["successful_updates"]+totals["amp_skipped"]==8400):
                raise RuntimeError("Incomplete or inconsistent child summary")
            state["completed"].append(dict(seed=row["seed"],arm=row["arm"],run=row["run"],best_epoch=summary["best_epoch"],
              best_validation_F1=summary["best_validation_F1"],optimizer_totals=totals,summary_sha256=sha(Path(row["run"])/"training_summary.json"),
              best_sha256=summary["best_sha256"],final_sha256=summary["final_sha256"]))
            state.update(current_committed_epoch=70,child_pid=None,heartbeat_utc=utc());atomic(status,state)
        state.update(state="TRAINING_COMPLETE_VALIDATION_COMPARISON_PENDING",completed_utc=utc(),heartbeat_utc=utc());atomic(status,state)
    except BaseException as error:
        state.update(state="FAILED",error=repr(error),traceback=traceback.format_exc(),heartbeat_utc=utc());atomic(status,state);raise
    finally:
        sleep_request(False);state["idle_sleep_request_active"]=False;state["heartbeat_utc"]=utc();atomic(status,state)
    return state
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--notice",required=True);main(p.parse_args().notice)
