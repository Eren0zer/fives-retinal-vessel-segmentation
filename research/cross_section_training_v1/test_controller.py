"""Controller state-machine tests with simulated children; no ML or power change."""
from pathlib import Path
import sys,json
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from research.cross_section_training_v1 import batch
DEST=ROOT/"artifacts/cross_section_training_preparation_v1_2026-12-02"
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x",encoding="utf-8") as f:json.dump(v,f)
def fixture(name):
    folder=DEST/"controller_tests"/name
    if folder.exists():raise RuntimeError("Refusing fixture overwrite")
    folder.mkdir(parents=True);home=folder/"home";ops=folder/"ops";ops.mkdir()
    rows=[]
    for i,(seed,arm) in enumerate((s,a) for s in (23,42,7) for a in ("section_bce","section_mass","section_cumulative")):
        cfg=folder/f"c{i}.json";write(cfg,dict(synthetic=True,seed=seed,arm=arm))
        rows.append(dict(seed=seed,arm=arm,config=str(cfg),sha256=batch.sha(cfg),run=str(folder/f"r{i}")))
    write(home/"prepared/MATRIX.json",dict(records=rows,sources={}))
    write(home/"READINESS.json",dict(status="READY_PENDING_LONG_RUN_NOTICE",evidence_files={str(home/"prepared/MATRIX.json"):batch.sha(home/"prepared/MATRIX.json")}))
    notice=ops/"synthetic_notice.json"
    write(notice,dict(scope=batch.SCOPE,user_notified=True,user_continuous_run_authorized=True,synthetic_only=True))
    return folder,home,ops,notice,rows

def run_case(name,fail_at=None,tamper=False,wrong_notice=False):
    folder,home,ops,notice,rows=fixture(name);calls=[]
    if tamper:Path(rows[0]["config"]).write_text("changed synthetic config")
    if wrong_notice:
        n=json.loads(notice.read_text());n["user_continuous_run_authorized"]=False;notice.write_text(json.dumps(n))
    class FakeChild:
        def __init__(self,args,**kwargs):
            p=args[args.index("--config")+1];row=next(r for r in rows if r["config"]==p)
            index=len(calls);calls.append(row);self.pid=10000+index;self.returncode=17 if index==fail_at else 0
            if self.returncode==0:
                run=Path(row["run"]);run.mkdir()
                write(run/"training_summary.json",dict(normal_exit=0,last_epoch=70,best_epoch=68,best_validation_F1=.8,
                  optimizer_totals=dict(attempts=8400,successful_updates=8399,amp_skipped=1),best_sha256="synthetic_best",final_sha256="synthetic_last"))
        def poll(self):return self.returncode
    with patch.object(batch,"HERE",home),patch.object(batch,"OPS",ops),patch.object(batch.subprocess,"Popen",FakeChild),patch.object(batch,"sleep_request",return_value=False):
        try:out=batch.main(notice);error=None
        except (ValueError,RuntimeError) as e:out=json.loads((ops/"STATUS.json").read_text()) if (ops/"STATUS.json").exists() else None;error=str(e)
    if tamper or wrong_notice:
        assert error and len(calls)==0 and not (ops/"STATUS.json").exists()
        return dict(case=name,passed=True,children_started=0)
    if fail_at is None:
        assert not error and out["state"]=="TRAINING_COMPLETE_VALIDATION_COMPARISON_PENDING" and len(out["completed"])==len(calls)==9
    else:
        assert error and out["state"]=="FAILED" and len(calls)==fail_at+1 and len(out["completed"])==fail_at
    assert out["idle_sleep_request_active"] is False
    return dict(case=name,passed=True,children_started=len(calls),state=out["state"],completed=len(out["completed"]))

def main():
    DEST.mkdir(exist_ok=True)
    results=[run_case("all9"),run_case("child_failure",fail_at=2),run_case("changed_config",tamper=True),run_case("missing_authorization",wrong_notice=True)]
    out=dict(status="PASS",cases=results,simulated_children_only=True,real_training_started=False,power_settings_changed=False,
      actual_execution_notice_created=False,real_process_launches=0)
    write(DEST/"CONTROLLER_CHECKS.json",out);print(json.dumps(out))
if __name__=="__main__":main()
