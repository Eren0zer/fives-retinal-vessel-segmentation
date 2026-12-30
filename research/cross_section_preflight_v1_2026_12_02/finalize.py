"""Transparent fit-only plan revision and final technical audit; no training."""
from pathlib import Path
import sys,json,hashlib,copy,gc
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"benchmark"))
import numpy as np,cv2,torch
from munch import Munch
from research.cross_section_preflight_v1_2026_12_02.geometry import DEST,read,sha,SectionCache
from research.cross_section_preflight_v1_2026_12_02.objective import *
from research.cross_section_preflight_v1_2026_12_02.check_runtime import param_sha
from research.branch_interval_full_v2.training import initialized_model
from research.quality_conditioning_v1.integration_v1.resources import windows_memory_sample
HERE=Path(__file__).resolve().parent

def main():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    plan=read(HERE/"PLAN.json");g=read(DEST/"GEOMETRY_CHECKS.json");r=read(DEST/"RESOURCE_CHECKS.json")
    checks={};empty=[]
    for row in g["records"]:
        if row["sections"]:continue
        p=ROOT/"data/FIVES/train/Ground truth"/row["file"];raw=cv2.imread(str(p),0)
        empty.append(dict(file=row["file"],native_shape=list(raw.shape),native_min=int(raw.min()),native_max=int(raw.max()),
          native_foreground_pixels=int((raw>127).sum()),sha256=sha(p)))
    checks["no_section_cases_are_native_empty_GT"]=all(e["native_max"]==0 for e in empty)
    checks["eligible_nonempty_images_have_sections"]=all(x["sections"]>=1 for x in g["records"] if x["thin_branch_points"]>0)
    checks["all_fit_images_retained_in_base_loader"]=read(DEST/"LOADER_CHECKS.json")["fit_images"]==480
    checks["all_group_coverage_ge_20percent"]=all(x["pooled_coverage"]>=.2 for x in g["groups"].values())
    allcov=g["groups"]["all"]["pooled_coverage"]
    checks["group_relative_coverage_gap_le_50percent"]=all(abs(v["pooled_coverage"]-allcov)/allcov<=.5 for v in g["groups"].values())
    # Revision is triggered by fit-only gradient scale, before any training/validation.
    if plan["coefficient"]!=.01:raise RuntimeError("Unexpected initial plan coefficient")
    effective=copy.deepcopy(plan);effective["coefficient"]=.005
    effective["status"]="EFFECTIVE_TECHNICAL_PLAN_BEFORE_ANY_TRAINING"
    effective["supersedes_plan_sha256"]=sha(HERE/"PLAN.json")
    effective["revision_reason"]="At lambda .01 mass-control median output-gradient ratio .30447 exceeded prespecified .25; halve the same coefficient for all three arms. No validation metrics or efficacy outcomes used."
    effective["empty_GT_guard_interpretation"]="Minimum one section applies only to images with eligible GT foreground. Two native-all-zero masks are retained in all base losses and receive zero section extra. Initial literal all-images guard failed and is disclosed."
    effective["no_efficacy_based_tuning"]=True
    effective["training_started"]=False
    with (HERE/"PLAN_EFFECTIVE.json").open("x",encoding="utf-8") as f:json.dump(effective,f,indent=2)
    derived={}
    for arm in ARMS:
        ratios=[v*.5 for v in r["gradient_checks"][arm]["weighted_ratios"]]
        med=float(np.median(ratios))
        derived[arm]=dict(ratios=ratios,median=med,maximum=max(ratios),derivation="Exact linear coefficient rescaling of eight saved fit-batch output-gradient ratios; not eight newly measured forwards")
        checks["revised_gradient_guard_"+arm]=.001<=med<=.25 and max(ratios)<=.5
    cfg=Munch.fromDict(read(ROOT/"research/branch_interval_full_v2/prepared/clce_seed23.json"))
    model,initial,rng=initialized_model(cfg);before=param_sha(model);model=model.cuda().train()
    cache=SectionCache();names=r["fit_names"][:4];samples=[]
    for name in names:
        rgb=cv2.cvtColor(cv2.imread(str(ROOT/"data/FIVES/train/Original"/name)),cv2.COLOR_BGR2RGB)
        rgb=cv2.resize(rgb,(512,512),interpolation=cv2.INTER_NEAREST)
        gt=cv2.resize(cv2.imread(str(ROOT/"data/FIVES/train/Ground truth"/name),0),(512,512),interpolation=cv2.INTER_NEAREST)>127
        samples.append((rgb.transpose(2,0,1).astype(np.float32)/255,gt.astype(np.float32),cache.get(name)))
    x=torch.from_numpy(np.stack([s[0] for s in samples])).cuda()
    y=torch.from_numpy(np.stack([s[1] for s in samples])[:,None]).cuda()
    meta=pack_sections([s[2] for s in samples],(4,512,512)).to("cuda")
    pbytes=sum(p.numel()*p.element_size() for p in model.parameters())
    reserve=torch.empty(3*pbytes//4,device="cuda",dtype=torch.float32)
    observed={}
    for arm in ARMS:
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):z=model(x);parts=SectionObjective(arm,.005)(z,y,meta)
        gb=torch.autograd.grad(parts["base"],z,retain_graph=True)[0].float()
        ge=torch.autograd.grad(parts["extra"],z,retain_graph=True)[0].float()
        ratio=float(.005*ge.norm()/gb.norm().clamp_min(1e-15))
        observed[arm]=dict(first_batch_weighted_gradient_ratio=ratio,expected=r["gradient_checks"][arm]["weighted_ratios"][0]*.5)
        checks["coefficient_linearity_confirmed_on_GPU_"+arm]=abs(ratio-observed[arm]["expected"])<1e-5
        (parts["total"]*1024.).backward()
        checks["revised_AMP_full_backward_finite_"+arm]=all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())
        del z,parts,gb,ge
    checks["disposable_model_parameters_unchanged"]=param_sha(model)==before
    checks["archived_base_loss_value_and_gradient_parity"]=r["base_value_and_output_gradient_match_archived_objective"]
    checks["all_three_seed_initializations_match"]=len(r["initializations"])==3 and all(x["matched_archived_control"] for x in r["initializations"])
    checks["initial_bound_sources_unchanged"]=r["bound_sources_unchanged"]
    checks["bound_sources_still_unchanged"]=all(sha(p)==s for p,s in r["bound_sources"].items())
    checks["all_7680_fit_D4_checks_passed"]=g["d4_image_code_checks"]==7680
    checks["numeric_checks_passed"]=read(DEST/"NUMERIC_CHECKS.json")["status"]=="PASS"
    checks["GPU_peak_under_90percent"]=r["peak_cuda_allocated_bytes"]/r["cuda_total_bytes"]<.9
    checks["forward_backward_slowdown_under_25percent"]=all(r["timing"][a]["relative_to_baseline"]<1.25 for a in ARMS)
    mem=windows_memory_sample()
    checks["available_RAM_ge_2GiB"]=mem["available_ram_bytes"]>=2*1024**3
    checks["available_commit_ge_3GiB"]=mem["available_commit_bytes"]>=3*1024**3
    registry=read(ROOT/"artifacts/quality_conditioning_v1/architecture_validation_v1/registry/REGISTRY.json")
    baseline=[]
    for item in registry["records"]:
        if item["arm"]!="A2":continue
        run=Path(item["run"])
        best=Path(item["best_checkpoint"]);last=run/"FIVES/CE_DiceLoss/checkpoint-epoch70.pth"
        a=sha(best);b=sha(last)
        valid=a==item["best_sha256"] and b==item["final_sha256"]
        checks["archived_checkpoint_hashes_seed"+str(item["seed"])]=valid
        summary=read(run/"training_summary.json")
        baseline.append(dict(seed=item["seed"],run=str(run),best_sha256=a,final_sha256=b,
          elapsed_seconds=summary.get("elapsed_seconds"),matched=valid))
    result=dict(status="PASS_TECHNICAL_PREFLIGHT" if all(checks.values()) else "FAIL_TECHNICAL_PREFLIGHT",
      checks=checks,coefficient=.005,initial_lambda_01_all_arms_guard_pass=False,
      initial_failure="section_mass median weighted output gradient .30447 > .25",
      revised_fit_gradient_ratios=derived,one_real_batch_GPU_confirmation=observed,native_empty_GT=empty,
      eligible_nonempty_images=478,retained_fit_images=480,archived_baseline_checkpoints=baseline,
      optimizer_steps=0,training_epochs=0,new_training_started=False,validation_forward_count=0,official_test_forward_count=0,
      current_memory=mem,limits=["Technical preflight does not establish novelty or model performance",
      "No long-run training/checkpoint adapter integration has been validated for this new objective",
      "Timing evidence is short and excludes validation/I/O/checkpoint overhead"],
      initial_plan_sha256=sha(HERE/"PLAN.json"),effective_plan_sha256=sha(HERE/"PLAN_EFFECTIVE.json"),
      source_files={str(p):sha(p) for p in HERE.glob("*.py")},
      evidence_files={str(DEST/n):sha(DEST/n) for n in ("NUMERIC_CHECKS.json","GEOMETRY_CHECKS.json","LOADER_CHECKS.json","RESOURCE_CHECKS.json","sections.npz")})
    with (DEST/"FINAL_PREFLIGHT.json").open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print(json.dumps({k:result[k] for k in ("status","checks","coefficient","native_empty_GT","eligible_nonempty_images","retained_fit_images","current_memory")}))
    del model,reserve;gc.collect();torch.cuda.empty_cache()
    if not all(checks.values()):raise RuntimeError("Final preflight guards failed")

if __name__=="__main__":main()
