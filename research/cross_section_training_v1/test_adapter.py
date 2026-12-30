"""Tiny synthetic adapter tests only; no FIVES optimizer step or validation inference."""
from pathlib import Path
import sys,json,copy,random,os,hashlib,gc
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"benchmark"))
import numpy as np,torch
from munch import Munch
from unittest.mock import patch
from torch.utils.data import Dataset,DataLoader,SubsetRandomSampler
from research.cross_section_training_v1 import training as module
from research.cross_section_training_v1.training import SectionTrainer
from research.cross_section_training_v1.data import collate,empty_sections
from research.cross_section_preflight_v1_2026_12_02.objective import ARMS
from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
from utils import run_safety as safety,training_state as states
from research.branch_interval_v1.cache import sha
HERE=Path(__file__).resolve().parent
DEST=ROOT/"artifacts/cross_section_training_preparation_v1_2026-12-02"
SYNTH=ROOT/"artifacts/xsec_adapter_s2"

class Closed:
    def __init__(self,**kwargs):pass
    def add_scalar(self,*args,**kwargs):pass
    def close(self):pass
    def flush(self):pass
    def observe(self):pass
    def summary(self):return {"synthetic":True}

class Toy(Dataset):
    def __init__(self,mode):self.mode=mode
    def __len__(self):return 8 if self.mode=="train" else 4
    def __getitem__(self,i):
        row=5+i%2
        mask=torch.zeros(1,12,12);mask[0,row,1:11]=1
        image=(mask*1.4-.5).repeat(3,1,1)
        if self.mode=="train":image=image+torch.rand_like(image)*.03+random.random()*.01+np.random.random()*.01
        coords=np.array([[[row+j,x] for j in range(-4,5)] for x in (4,7)],np.int64)
        labels=np.zeros((2,9),np.float32);labels[:,4]=1
        meta=dict(coords=coords,labels=labels,branch=np.array([0,0],np.int32)) if self.mode=="train" else empty_sections()
        return dict(image=image,mask=mask,quality=torch.tensor([i%2,0,0],dtype=torch.float32),
          file=f"toy{i}.png",geometry=0,paths=meta)

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.conv=torch.nn.Conv2d(3,4,1);self.bn=torch.nn.BatchNorm2d(4)
        self.drop=torch.nn.Dropout2d(.2);self.out=torch.nn.Conv2d(4,1,1)
    def forward(self,x):return self.out(self.drop(self.bn(self.conv(x))))

def seed_all():
    random.seed(23);np.random.seed(23);torch.manual_seed(23);torch.cuda.manual_seed_all(23)
    os.environ["PYTHONHASHSEED"]="23"
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def loader(mode,workers,device):
    data=Toy(mode);train=mode=="train"
    return DataLoader(data,batch_size=2,drop_last=True,num_workers=workers,persistent_workers=False,
      sampler=SubsetRandomSampler(range(len(data)),generator=torch.Generator().manual_seed(24 if train else 56)),
      generator=torch.Generator().manual_seed(25 if train else 57),pin_memory=device=="cuda",collate_fn=collate)

def config(name,arm,amp=False,workers=0,epochs=3):
    seed_all();traces=[];ld=loader("train",0,"cpu")
    for epoch in range(1,epochs+1):
        audit=BatchAudit([f"toy{i}.png" for i in range(8)])
        for batch in ld:audit.add(batch)
        traces.append(dict(epoch=epoch,**audit.finish()))
    sources={str(p):sha(p) for p in HERE.glob("*.py")}
    sources[str(ROOT/"research/cross_section_preflight_v1_2026_12_02/objective.py")]=sha(ROOT/"research/cross_section_preflight_v1_2026_12_02/objective.py")
    return Munch.fromDict(dict(save_dir=str(SYNTH/"runs"/name/"seed23"),seed=23,random_seed=55,epochs=epochs,save_period=1,val_per_epochs=1,
      amp=amp,size=12,batch_size=2,num_workers=workers,threshold=.5,
      model=dict(type="Tiny",args={}),dataset=dict(type="SYNTHETIC"),loss=dict(type="BranchObjective",args={}),
      optimizer=dict(type="Adam",args=dict(lr=.001,weight_decay=.00001)),
      lr_scheduler=dict(type="CosineAnnealingLR",args=dict(T_max=70)),
      branch=dict(arm=arm,coefficient=.005,execution_gate="notified_execution",notice=dict(path="synthetic-notice",sha256="synthetic-binding"),
        sources=sources,baseline_traces=traces)))

def make(cfg,resume=None,cls=SectionTrainer,inject_skip=False):
    seed_all();device="cuda" if cfg.amp else "cpu";model=Tiny()
    fit=loader("train",cfg.num_workers,device);val=loader("val",cfg.num_workers,device)
    contract=Munch(fit_names=[f"toy{i}.png" for i in range(8)])
    trainer=cls(model,cfg,contract,fit,val,device,resume=resume)
    if inject_skip and resume is None:
        calls=[0]
        def poison(grad):
            calls[0]+=1
            return torch.full_like(grad,float("inf")) if calls[0]==1 else grad
        model.conv.weight.register_hook(poison)
    return trainer

def pointer(cfg):return Path(cfg.save_dir)/"SYNTHETIC/BranchObjective/resume.json"
def payload(cfg):
    p=json.loads(pointer(cfg).read_text());return torch.load(states.reference_path(pointer(cfg).parent,p["last"]),map_location="cpu",weights_only=False)

def equal(a,b):
    if torch.is_tensor(a):assert torch.equal(a,b),"Saved tensor mismatch"
    elif isinstance(a,np.ndarray):assert np.array_equal(a,b)
    elif isinstance(a,dict):
        assert set(a)==set(b)
        for key in a:equal(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b,(a,b)

def equivalent(a,b):
    aa,bb=payload(a),payload(b)
    for key in ("epoch","state_dict","optimizer","lr_scheduler","amp_scaler","best_f1","best_epoch","metrics_history","rng","loaders","environment","optimizer_step_counters"):
        try:equal(aa[key],bb[key])
        except AssertionError as e:raise AssertionError("Resume differs in "+key) from e
    for name in ("val_metrics.csv","optimizer_steps.csv"):
        assert (Path(a.save_dir)/name).read_bytes()==(Path(b.save_dir)/name).read_bytes()
    for cfg in (a,b):
        p=json.loads(pointer(cfg).read_text())
        for role in ("last","best"):assert sha(states.reference_path(pointer(cfg).parent,p[role]))==p[role]["sha256"]
        assert sha(pointer(cfg).parent/"checkpoint-best.pth")==p["best"]["sha256"]
        assert all(row["val_extra_loss"]==0 for row in payload(cfg)["metrics_history"])

def compare_case(name,arm,amp=False,workers=0,inject=False,epochs=3):
    full=config(name+"_full",arm,amp,workers,epochs);part=config(name+"_part",arm,amp,workers,epochs)
    make(full,inject_skip=inject).train()
    make(part,inject_skip=inject).train(stop_after_epoch=1)
    resumed=make(part,resume=pointer(part),inject_skip=inject)
    assert resumed.start_epoch==2
    resumed.train();equivalent(full,part)
    state=payload(part);totals=state["optimizer_step_counters"]["totals"]
    assert totals["attempts"]==epochs*4 and totals["successful_updates"]+totals["amp_skipped"]==totals["attempts"]
    if inject:assert totals["amp_skipped"]>=1 and state["amp_scaler"]["scale"]<65536
    return dict(case=name,arm=arm,device="cuda" if amp else "cpu",workers=workers,epochs=epochs,
      exact_model_optimizer_scheduler_scaler_RNG_loader_metrics=True,totals=totals)

class TieTrainer(SectionTrainer):
    def _valid_epoch(self,epoch):
        result=super()._valid_epoch(epoch);result["F1"]=.5;return result

def main():
    if (DEST/"ADAPTER_CHECKS.json").exists():raise RuntimeError("Refusing test overwrite")
    DEST.mkdir(exist_ok=True);SYNTH.mkdir(exist_ok=False)
    torch.set_num_threads(2);results=[];checks={}
    notice=dict(path="synthetic-notice",sha256="synthetic-binding")
    with patch.object(safety,"ROOT",SYNTH),patch.object(safety,"PROTECTED",SYNTH/"runs/protected"),         patch.object(module,"verify_notice",return_value=notice),         patch.object(module,"ResourceProbe",Closed),patch.object(module.Trainer.__init__.__globals__["tensorboard"],"SummaryWriter",Closed):
        bad=config("missing_notice",ARMS[0]);bad.branch.execution_gate="preparation_only"
        try:make(bad)
        except ValueError:checks["missing_notice_rejected_before_run_creation"]=not Path(bad.save_dir).exists()
        else:raise AssertionError("Missing notice accepted")
        for arm in ARMS:
            results.append(compare_case("cpu_"+arm,arm))
            print(json.dumps({"completed_synthetic_case":arm,"device":"cpu"}),flush=True)
        # Strict greater-than selection must preserve epoch 1 under exact ties.
        tied=config("tie",ARMS[-1]);make(tied,cls=TieTrainer).train()
        checks["best_tie_retains_first_epoch"]=payload(tied)["best_epoch"]==1
        # Crash before and after the journal's atomic pointer publication.
        for fault in ("before","after"):
            ref=config(fault+"_reference",ARMS[-1]);part=config(fault+"_interrupted",ARMS[-1])
            make(ref).train();make(part).train(stop_after_epoch=1)
            p=pointer(part).read_bytes();trainer=make(part,resume=pointer(part))
            real_atomic=states.atomic_json;real_sync=states.sync_exports
            def fail_atomic(path,value):
                if Path(path).name=="resume.json" and value["last"]["epoch"]==2:raise OSError("synthetic pre-commit interruption")
                return real_atomic(path,value)
            def fail_sync(tr,pointer_value):
                if pointer_value["last"]["epoch"]==2:raise OSError("synthetic post-commit interruption")
                return real_sync(tr,pointer_value)
            with patch.object(states,"atomic_json",side_effect=fail_atomic) if fault=="before" else patch.object(states,"sync_exports",side_effect=fail_sync):
                try:trainer.train(stop_after_epoch=2)
                except OSError:pass
                else:raise AssertionError("Fault injection not reached")
            if fault=="before":assert pointer(part).read_bytes()==p
            resumed=make(part,resume=pointer(part));assert resumed.start_epoch==(2 if fault=="before" else 3)
            resumed.train();equivalent(ref,part)
            checks["crash_"+fault+"_commit_exact_recovery"]=True
        guard=config("config_guard",ARMS[-1]);make(guard).train(stop_after_epoch=1)
        changed=copy.deepcopy(guard);changed.branch.coefficient=.01
        try:make(changed,resume=pointer(guard))
        except ValueError as e:checks["changed_config_rejected"]="config mismatch" in str(e).lower()
        else:raise AssertionError("Changed config accepted")
        lock=states.RunLock(guard.save_dir)
        try:
            try:states.RunLock(guard.save_dir)
            except RuntimeError:checks["concurrent_run_lock_rejected"]=True
            else:raise AssertionError("Concurrent writer accepted")
        finally:lock.close()
        corrupt=config("corrupt",ARMS[-1]);make(corrupt).train(stop_after_epoch=1)
        ptr=json.loads(pointer(corrupt).read_text());target=states.reference_path(pointer(corrupt).parent,ptr["last"])
        assert target.resolve().is_relative_to(SYNTH.resolve())
        target.write_bytes(b"intentional synthetic corruption")
        try:make(corrupt,resume=pointer(corrupt))
        except ValueError as e:checks["corrupt_payload_rejected"]="hash mismatch" in str(e).lower()
        else:raise AssertionError("Corrupt checkpoint accepted")
        if not torch.cuda.is_available():raise RuntimeError("CUDA AMP tests cannot be reported PASS without CUDA")
        results.append(compare_case("cuda_skip",ARMS[-1],amp=True,inject=True,epochs=2))
        print(json.dumps({"completed_synthetic_case":"cuda_skip","device":"cuda"}),flush=True)
        results.append(compare_case("cuda_spawn2",ARMS[-1],amp=True,workers=2,epochs=2))
        checks["all_validation_section_extras_zero"]=True
    output=dict(status="PASS" if all(checks.values()) else "FAIL",checks=checks,cases=results,
      real_FIVES_optimizer_steps=0,real_FIVES_model_forward_count=0,real_FIVES_training_epochs=0,
      synthetic_only=True,production_notice_created=False,
      caveat="Exact resume shown for the tiny synthetic network and this adapter, not a proof of bitwise full U-Net equality.",
      source_files={str(p):sha(p) for p in HERE.glob("*.py")})
    with (DEST/"ADAPTER_CHECKS.json").open("x",encoding="utf-8") as f:json.dump(output,f,indent=2)
    print(json.dumps({k:v for k,v in output.items() if k!="source_files"}),flush=True)
    if not all(checks.values()):raise RuntimeError("Adapter guard failure")
if __name__=="__main__":main()
