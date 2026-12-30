"""Small constructor/source/ownership guards; synthetic fixtures only."""
from pathlib import Path
import sys,json
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"benchmark"))
import torch
from munch import Munch
from research.cross_section_training_v1 import training as module,batch
from research.cross_section_training_v1.test_adapter import config,Closed,Tiny
from research.cross_section_training_v1.test_controller import fixture
from research.branch_interval_v1.cache import sha
DEST=ROOT/"artifacts/cross_section_training_preparation_v1_2026-12-02"

def main():
    checks={};notice=dict(path="synthetic-notice",sha256="synthetic-binding")
    cfg=config("extra_guard","section_cumulative")
    for kind in ("dict","Munch"):
        cfg.branch.notice=dict(notice) if kind=="dict" else Munch(notice)
        with patch.object(module,"verify_notice",return_value=notice),patch.object(module.Trainer,"__init__",return_value=None) as init,patch.object(module,"ResourceProbe",Closed):
            module.SectionTrainer(Tiny(),cfg,Munch(fit_names=[]),None,None,"cpu")
            checks["constructor_notice_"+kind]=init.call_count==1
    marker=DEST/"synthetic_source_marker.txt"
    with marker.open("xb") as f:f.write(b"original")
    cfg.branch.sources[str(marker)]=sha(marker)
    marker.write_bytes(b"intentional synthetic source mutation")
    with patch.object(module,"verify_notice",return_value=notice):
        try:module.SectionTrainer(Tiny(),cfg,Munch(fit_names=[]),None,None,"cpu")
        except ValueError as e:checks["source_change_rejected_before_run_creation"]="changed" in str(e).lower() and not Path(cfg.save_dir).exists()
        else:raise AssertionError("Source mutation accepted")
    marker.write_bytes(b"original")
    folder,home,ops,n,rows=fixture("existing_run_guard")
    Path(rows[0]["run"]).mkdir()
    with patch.object(batch,"HERE",home),patch.object(batch,"OPS",ops),patch.object(batch.subprocess,"Popen",side_effect=AssertionError("Child should not launch")):
        try:batch.main(n)
        except ValueError:checks["existing_run_rejected_without_child"]=not (ops/"STATUS.json").exists()
        else:raise AssertionError("Existing run accepted")
    out=dict(status="PASS" if all(checks.values()) else "FAIL",checks=checks,synthetic_only=True,real_training_started=False)
    with (DEST/"ADAPTER_GUARDS.json").open("x",encoding="utf-8") as f:json.dump(out,f,indent=2)
    print(json.dumps(out))
    if not all(checks.values()):raise RuntimeError("Guard check failed")
if __name__=="__main__":main()
