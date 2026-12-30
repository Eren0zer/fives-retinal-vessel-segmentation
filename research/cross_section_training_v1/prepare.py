"""Nine immutable preparation-only configs; no model training or notice creation."""
from pathlib import Path
import sys,json,copy
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"benchmark"))
from research.cross_section_training_v1.training import HERE,OPS,ARMS,RUN_NAMES,verify_files,require
from research.branch_interval_v1.cache import read,sha
PREP=ROOT/"artifacts/cross_section_training_preparation_v1_2026-12-02"
DIAG=ROOT/"artifacts/cross_section_preflight_v1_2026-12-02"
METHOD=ROOT/"research/cross_section_preflight_v1_2026_12_02"

def prepare():
    require(not (HERE/"prepared").exists(),"Existing preparation matrix refused")
    for name in ("ADAPTER_CHECKS.json","ADAPTER_GUARDS.json","LOADER_CHECKS.json","CONTROLLER_CHECKS.json"):
        require(read(PREP/name)["status"]=="PASS","Integration evidence not passed:"+name)
    require(read(DIAG/"FINAL_PREFLIGHT.json")["status"]=="PASS_TECHNICAL_PREFLIGHT","Technical preflight missing")
    sources=dict(read(ROOT/"research/branch_interval_full_v2/prepared/MATRIX.json")["sources"])
    for directory in (HERE,METHOD):
        sources.update({str(p):sha(p) for p in directory.glob("*.py")})
    for p in [METHOD/"PLAN_EFFECTIVE.json",DIAG/"sections.npz",DIAG/"GEOMETRY_CHECKS.json",DIAG/"RAW_INPUT_IDENTITY.json",
              DIAG/"FINAL_PREFLIGHT.json",HERE/"PLAN.json",PREP/"ADAPTER_CHECKS.json",PREP/"ADAPTER_GUARDS.json",PREP/"LOADER_CHECKS.json",PREP/"CONTROLLER_CHECKS.json"]:
        sources[str(p)]=sha(p)
    verify_files(sources)
    (HERE/"prepared").mkdir();records=[];normalized=[]
    for seed in (23,42,7):
        old=read(ROOT/f"research/branch_interval_full_v2/prepared/clce_seed{seed}.json")
        for arm in ARMS:
            cfg=copy.deepcopy(old);cfg["save_dir"]=str(ROOT/"runs/xsec_v1"/RUN_NAMES[arm]/f"seed{seed}")
            require(not Path(cfg["save_dir"]).exists(),"Study destination already exists")
            cfg["branch"].update(arm=arm,coefficient=.005,kind="cross_section_full70",execution_gate="preparation_only",
              sources=sources,cache_directory=str(DIAG),section_points=9,section_spec=read(METHOD/"PLAN_EFFECTIVE.json")["geometry"],
              aggregation="within branch mean; branches within image mean; all batch images mean; empty extra zero",
              validation_extra_policy="zero; unchanged base objective and legacy strict-greater F1 checkpoint selection")
            cfg["branch"].pop("window",None);cfg["branch"].pop("rho",None)
            n=copy.deepcopy(cfg);n.pop("save_dir");n.pop("branch")
            o=copy.deepcopy(old);o.pop("save_dir");o.pop("branch")
            require(n==o,"Non-method protocol field changed")
            normalized.append((seed,arm,n))
            temporary=Path(cfg["save_dir"])/"FIVES/BranchObjective/resume_states"/(".epoch-70-"+"0"*32+".pth."+"0"*32+".tmp")
            require(len(str(temporary))<250,"Windows path length margin missing")
            p=HERE/"prepared"/f"{arm}_seed{seed}.json"
            with p.open("x",encoding="utf-8") as f:json.dump(cfg,f,indent=2)
            records.append(dict(seed=seed,arm=arm,run=cfg["save_dir"],config=str(p),sha256=sha(p),maximum_journal_temp_path_chars=len(str(temporary))))
    for seed in (23,42,7):
        nn=[n for s,a,n in normalized if s==seed]
        require(all(x==nn[0] for x in nn),"Within-seed data/optimizer/model mismatch")
    check=dict(status="PASS",configs=9,seeds=[23,42,7],arms=list(ARMS),same_non_method_protocol_as_archived_controls=True,
       all_run_paths_fresh=True,max_journal_temp_path_chars=max(x["maximum_journal_temp_path_chars"] for x in records),
       coefficient=.005,epochs_per_run=70,attempts_per_run=8400,total_attempts=75600,training_started=False,execution_notice_created=False)
    with (PREP/"CONFIG_CHECKS.json").open("x",encoding="utf-8") as f:json.dump(check,f,indent=2)
    matrix=dict(records=records,sources=sources,new_runs=9,reused_plain_control_runs=3,epochs=70,planned_attempts=75600,
      evaluation_status="training summaries available on completion; per-image validation comparison is a separate subsequent stage",
      real_training_started=False,official_test_run=False)
    with (HERE/"prepared/MATRIX.json").open("x",encoding="utf-8") as f:json.dump(matrix,f,indent=2)
    evidence={str(p):sha(p) for p in [HERE/"prepared/MATRIX.json",PREP/"CONFIG_CHECKS.json",PREP/"ADAPTER_CHECKS.json",PREP/"ADAPTER_GUARDS.json",
      PREP/"LOADER_CHECKS.json",PREP/"CONTROLLER_CHECKS.json",DIAG/"FINAL_PREFLIGHT.json",HERE/"PLAN.json"]}
    with (HERE/"READINESS.json").open("x",encoding="utf-8") as f:json.dump(dict(status="READY_PENDING_LONG_RUN_NOTICE",
       evidence_files=evidence,real_training_started=False,execution_notice_created=False,training_launch_authorized=False),f,indent=2)
    OPS.mkdir(exist_ok=True,parents=True)
    with (OPS/"PREPARATION.json").open("x",encoding="utf-8") as f:json.dump(check,f,indent=2)
    print(json.dumps(check))
    return check
