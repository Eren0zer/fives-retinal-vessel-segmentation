"""Production-wrapper tensor/RNG parity; real fit/val loading only, no model forward."""
from pathlib import Path
import sys,json,hashlib,gc
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"benchmark"))
import torch,cv2
from munch import Munch
from research.quality_conditioning_v1.integration_v1.data_adapter import frozen_loaders
from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
from research.cross_section_training_v1.data import loaders
from research.branch_interval_v1.cache import read,sha
DEST=ROOT/"artifacts/cross_section_training_preparation_v1_2026-12-02"

def collect(loader,names,metadata=False):
    records={};audit=BatchAudit(names) if loader.dataset.mode=="train" else None
    for batch in loader:
        if audit:audit.add(batch)
        if metadata:
            m=batch["paths"]
            if loader.dataset.mode=="train":
                assert torch.equal(batch["mask"].reshape(-1)[m.indices],m.labels)
            else:assert m.indices.numel()==0 and m.weights.numel()==0
        for i,name in enumerate(batch["file"]):
            assert name not in records
            records[name]=dict(image=hashlib.sha256(batch["image"][i].numpy().tobytes()).hexdigest(),
              mask=hashlib.sha256(batch["mask"][i].numpy().tobytes()).hexdigest(),geometry=int(batch["geometry"][i]))
    return records,audit.finish() if audit else None

def main():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    cfg=Munch.fromDict(read(ROOT/"research/branch_interval_full_v2/prepared/clce_seed23.json"))
    contract,fit,val=frozen_loaders(cfg)
    before_fit,trace=collect(fit,contract.fit_names);before_val,_=collect(val,contract.val_names)
    del fit,val;gc.collect()
    print(json.dumps({"stage":"reference_loader_finished","fit":480,"val":120,"model_forwards":0}),flush=True)
    _,fit,val=loaders(cfg,pin_memory=True)
    after_fit,newtrace=collect(fit,contract.fit_names,True);after_val,_=collect(val,contract.val_names,True)
    binding=next(x for x in read(ROOT/"research/branch_interval_full_v2/prepared/BASELINE_BINDING.json") if x["seed"]==23)
    checks=dict(fit_tensors_byte_identical=before_fit==after_fit,val_tensors_byte_identical=before_val==after_val,
      trace_identical=trace==newtrace,archived_first_epoch_trace_match=all(newtrace[k]==binding["traces"][0][k] for k in newtrace),
      fit480_val120_membership=len(after_fit)==480 and len(after_val)==120,workers2=fit.num_workers==val.num_workers==2,
      validation_sections_empty=True,all_fit_section_labels_match=True)
    result=dict(status="PASS" if all(checks.values()) else "FAIL",checks=checks,trace=newtrace,fit_images=480,validation_images_loaded=120,
      real_model_forward_count=0,real_optimizer_steps=0,official_test_loaded=0,
      note="Validation pixels were loaded for tensor/loader parity only, not evaluated by a model or used for candidate selection")
    with (DEST/"LOADER_CHECKS.json").open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)
    if not all(checks.values()):raise RuntimeError("Production loader mismatch")
if __name__=="__main__":main()
