"""Fit-only loader, initialization, gradient and resource audit; no optimizer."""
from pathlib import Path
import sys,json,hashlib,time,statistics,gc,copy,math
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"benchmark"))
import numpy as np,torch,cv2
from munch import Munch
from research.cross_section_preflight_v1_2026_12_02.geometry import DEST,SectionCache,read,sha
from research.cross_section_preflight_v1_2026_12_02.data import loaders
from research.cross_section_preflight_v1_2026_12_02.objective import SectionObjective,ARMS,pack_sections
from research.branch_interval_full_v2.training import initialized_model
from research.quality_conditioning_v1.integration_v1.batch_audit import BatchAudit
from research.quality_conditioning_v1.integration_v1.resources import windows_memory_sample
from research.quality_conditioning_v1.integration_v1.losses import QualityObjective
HERE=Path(__file__).resolve().parent

def param_sha(model):
    h=hashlib.sha256()
    for k,p in model.named_parameters():h.update(k.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def tensors(loader,names,attached):
    audit=BatchAudit(names);records={}
    for batch in loader:
        audit.add(batch)
        if attached:
            meta=batch["sections"];actual=batch["mask"].reshape(-1)[meta.indices]
            if not torch.equal(actual,meta.labels):raise RuntimeError("Attached section labels differ from transformed loader GT")
        for i,name in enumerate(batch["file"]):
            if name in records:raise RuntimeError("Duplicate fit sample")
            records[name]=dict(image=hashlib.sha256(batch["image"][i].numpy().tobytes()).hexdigest(),
              mask=hashlib.sha256(batch["mask"][i].numpy().tobytes()).hexdigest(),geometry=int(batch["geometry"][i]))
    return records,audit.finish()

def main():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    cfg=Munch.fromDict(read(ROOT/"research/branch_interval_full_v2/prepared/clce_seed23.json"))
    plan=read(HERE/"PLAN.json")
    numeric=read(DEST/"NUMERIC_CHECKS.json")
    if numeric["status"]!="PASS":raise RuntimeError("Numeric guard not passed")
    if not torch.cuda.is_available():raise RuntimeError("CUDA required for resource audit")
    memory=windows_memory_sample()
    if memory["available_ram_bytes"]<2*1024**3 or memory["available_commit_bytes"]<3*1024**3:raise RuntimeError("Insufficient host memory")
    # Check existing bound sources without rewriting any of them.
    protected={str(p):s for p,s in cfg.branch.sources.items()}
    protected[str(HERE/"PLAN.json")]=sha(HERE/"PLAN.json")
    protected[str(ROOT/"research/novel_method_audit_v2_2026-12-02/RAPOR.md")]=sha(ROOT/"research/novel_method_audit_v2_2026-12-02/RAPOR.md")
    mismatch=[p for p,s in protected.items() if sha(p)!=s]
    if mismatch:raise RuntimeError("Bound source mismatch:"+repr(mismatch))
    contract,loader=loaders(cfg,False)
    t=time.monotonic();before,trace=tensors(loader,contract.fit_names,False);oldseconds=time.monotonic()-t
    del loader;gc.collect()
    _,loader=loaders(cfg,True)
    t=time.monotonic();after,newtrace=tensors(loader,contract.fit_names,True);newseconds=time.monotonic()-t
    del loader;gc.collect()
    binding=read(ROOT/"research/branch_interval_full_v2/prepared/BASELINE_BINDING.json")
    anchor=next(x for x in binding if x["seed"]==23)
    trace_matches=all(newtrace[k]==anchor["traces"][0][k] for k in newtrace)
    parity=dict(status="PASS" if before==after and trace==newtrace and trace_matches else "FAIL",fit_images=480,
      validation_images_forwarded=0,all_fit_image_mask_tensors_byte_identical=before==after,order_geometry_identical=trace==newtrace,
      archived_first_epoch_trace_matched=trace_matches,trace=newtrace,baseline_loader_seconds=oldseconds,
      section_loader_seconds=newseconds,num_workers=2,all_attached_section_labels_checked=True)
    with (DEST/"LOADER_CHECKS.json").open("x",encoding="utf-8") as f:json.dump(parity,f,indent=2)
    if parity["status"]!="PASS":raise RuntimeError("Fit loader mismatch")
    initials=[]
    for seed in (23,42,7):
        cc=Munch.fromDict(read(ROOT/f"research/branch_interval_full_v2/prepared/clce_seed{seed}.json"))
        model,initial,rng=initialized_model(cc)
        initials.append(dict(seed=seed,initialization_sha256=initial,rng_sha256=rng,matched_archived_control=True))
        del model;gc.collect()
    model,initial,rng=initialized_model(cfg);fingerprint=param_sha(model)
    model=model.cuda().train()
    cache=SectionCache()
    # Prespecified first 32 fit names; not selected by labels, quality or validation.
    names=list(contract.fit_names[:32]);samples=[]
    for name in names:
        rgb=cv2.imread(str(ROOT/"data/FIVES/train/Original"/name))
        gt=cv2.imread(str(ROOT/"data/FIVES/train/Ground truth"/name),0)
        rgb=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB),(512,512),interpolation=cv2.INTER_NEAREST)
        gt=cv2.resize(gt,(512,512),interpolation=cv2.INTER_NEAREST)>127
        samples.append((rgb.transpose(2,0,1).astype(np.float32)/255,gt.astype(np.float32),cache.get(name)))
    criteria={arm:SectionObjective(arm,plan["coefficient"]).cuda() for arm in ARMS}
    ratios={arm:[] for arm in ARMS};extra_values={arm:[] for arm in ARMS};base_parity=[]
    reference=QualityObjective(torch.tensor(contract.positive_weights)).cuda()
    torch.cuda.reset_peak_memory_stats()
    for start in range(0,32,4):
        chunk=samples[start:start+4]
        x=torch.from_numpy(np.stack([s[0] for s in chunk])).cuda()
        y=torch.from_numpy(np.stack([s[1] for s in chunk])[:,None]).cuda()
        meta=pack_sections([s[2] for s in chunk],(4,512,512)).to("cuda")
        with torch.autocast("cuda",dtype=torch.float16):
            z=model(x);parts={arm:c(z,y,meta) for arm,c in criteria.items()}
            out=Munch(segmentation_logits=z,quality_logits=None)
            old=reference(out,y,torch.zeros((4,3),device="cuda")).segmentation
        gb=torch.autograd.grad(parts[ARMS[0]]["base"],z,retain_graph=True)[0].float()
        gr=torch.autograd.grad(old,z,retain_graph=True)[0].float()
        base_parity.append(bool(torch.equal(parts[ARMS[0]]["base"],old) and torch.equal(gb,gr)))
        for arm in ARMS:
            ge=torch.autograd.grad(parts[arm]["extra"],z,retain_graph=True)[0].float()
            if not torch.isfinite(ge).all() or not torch.isfinite(gb).all():raise RuntimeError("Nonfinite real-data gradient")
            ratios[arm].append(float(plan["coefficient"]*ge.norm()/gb.norm().clamp_min(1e-15)))
            extra_values[arm].append(float(parts[arm]["extra"].detach()))
        del z,parts,old,gb,gr,ge
    grad_checks={}
    for arm in ARMS:
        med=statistics.median(ratios[arm]);maximum=max(ratios[arm])
        grad_checks[arm]=dict(weighted_ratios=ratios[arm],median=med,maximum=maximum,
          median_guard_pass=plan["gradient_guard"]["lower"]<=med<=plan["gradient_guard"]["upper"],
          maximum_guard_pass=maximum<=plan["gradient_guard"]["max_single_batch_ratio"],
          extra_values=extra_values[arm])
    # Hold an Adam moment + temporary tensor reserve; no optimizer object is created.
    parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
    reserve=torch.empty(3*parameter_bytes//4,device="cuda",dtype=torch.float32)
    times={};scale=1024.0
    for arm in ("baseline",)+ARMS:
        runs=[]
        for rep in range(5):
            model.zero_grad(set_to_none=True);torch.cuda.synchronize();t=time.perf_counter()
            with torch.autocast("cuda",dtype=torch.float16):
                zz=model(x)
                if arm=="baseline":
                    loss=reference(Munch(segmentation_logits=zz,quality_logits=None),y,torch.zeros((4,3),device="cuda")).segmentation
                else:loss=criteria[arm](zz,y,meta)["total"]
            (scale*loss).backward();torch.cuda.synchronize()
            elapsed=time.perf_counter()-t
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):raise RuntimeError("Nonfinite disposable full backward")
            if rep>=2:runs.append(elapsed)
            del zz,loss
        times[arm]=dict(samples_seconds=runs,median_seconds=statistics.median(runs))
    for arm in ARMS:
        times[arm]["relative_to_baseline"]=times[arm]["median_seconds"]/times["baseline"]["median_seconds"]
        times[arm]["kernel_only_70epoch_hours"]=times[arm]["median_seconds"]*120*70/3600
    memory_after=windows_memory_sample()
    total_cuda=torch.cuda.get_device_properties(0).total_memory
    result=dict(status="COMPLETED_DIAGNOSTIC_NOT_TRAINING_READINESS",optimizer_steps=0,training_epochs=0,fit_names=names,
      validation_forward_count=0,official_test_forward_count=0,initializations=initials,
      base_value_and_output_gradient_match_archived_objective=all(base_parity),gradient_checks=grad_checks,timing=times,
      parameter_bytes=parameter_bytes,Adam_sized_reserve_bytes=3*parameter_bytes,backward_scale=scale,
      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
      cuda_total_bytes=total_cuda,current_memory=memory_after,parameters_unchanged=param_sha(model)==fingerprint,
      caveats=["Disposable model BN running buffers can update; never saved or reused for training",
        "Kernel-only timing omits validation, I/O and checkpoint overhead; not a completion guarantee",
        "GPU temperature or clock variations can affect short sequential timing","Eight fit batches are not efficacy validation"],
      bound_sources_unchanged=all(sha(p)==s for p,s in protected.items()),bound_sources=protected,
      source_files={str(p):sha(p) for p in HERE.glob("*.py")})
    with (DEST/"RESOURCE_CHECKS.json").open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print(json.dumps({k:result[k] for k in ("status","parameters_unchanged","base_value_and_output_gradient_match_archived_objective","gradient_checks","timing","peak_cuda_allocated_bytes","current_memory","bound_sources_unchanged")}))
    del model,reserve;gc.collect();torch.cuda.empty_cache()

if __name__=="__main__":main()
