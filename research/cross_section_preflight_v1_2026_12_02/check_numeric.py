"""Targeted mathematical, CPU/autograd and CUDA/AMP checks; no optimizer."""
from pathlib import Path
import sys,json,itertools
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"benchmark"))
import numpy as np,torch
import torch.nn.functional as F
from utils.losses import CE_DiceLoss
from research.cross_section_preflight_v1_2026_12_02.objective import *
from research.cross_section_preflight_v1_2026_12_02.geometry import DEST,transform_coords,transformed_mask,extract

def main():
    torch.set_num_threads(2);torch.manual_seed(1701);checks={}
    ys=torch.tensor([[0,0,0,0,1,0,0,0,0],[0,0,0,1,1,1,0,0,0]],dtype=torch.double)
    p=torch.tensor([[.02,.04,.08,.15,.32,.23,.17,.09,.03],[.1,.07,.18,.31,.58,.41,.29,.13,.06]],dtype=torch.double,requires_grad=True)
    checks["double_autograd_gradcheck"]=torch.autograd.gradcheck(lambda a:cumulative_values(a,ys),(p,),eps=1e-6,atol=1e-5,rtol=1e-3)
    checks["reflection_invariance"]=torch.allclose(cumulative_values(p,ys),cumulative_values(p.flip(1),ys.flip(1)),atol=1e-12,rtol=0)
    labels=np.zeros((2,9),np.float32);labels[0,4]=1;labels[1,3:6]=1
    coords=np.array([[[5,j+1] for j in range(9)],[[7,j+1] for j in range(9)]],np.int64)
    sample=dict(coords=coords,labels=labels,branch=np.array([0,1],np.int32))
    packed=pack_sections([sample],(1,12,12))
    checks["weights_sum"]=abs(float(packed.weights.sum())-1)<1e-6
    # Duplicating one branch section must not double that branch's contribution.
    dup=dict(coords=coords[[0,0,1]],labels=labels[[0,0,1]],branch=np.array([0,0,1],np.int32))
    z=torch.randn(1,1,12,12,dtype=torch.double,requires_grad=True)
    checks["branch_balance_duplicate_invariance"]=all(torch.allclose(section_extra(z,packed,arm),section_extra(z,pack_sections([dup],(1,12,12)),arm)) for arm in ARMS)
    y=torch.zeros_like(z)
    for c,l in zip(coords,labels):y[0,0,c[:,0],c[:,1]]=torch.from_numpy(l).to(y.dtype)
    for arm in ARMS:
        checks["logit_gradcheck_"+arm]=torch.autograd.gradcheck(lambda zz:section_extra(zz,packed,arm),(z,),eps=1e-6,atol=1e-5,rtol=1e-3)
        a=SectionObjective(arm,0)(z,y)["total"];b=CE_DiceLoss().cpu()(z,y)
        ga=torch.autograd.grad(a,z,retain_graph=True)[0];gb=torch.autograd.grad(b,z,retain_graph=True)[0]
        checks["zero_coefficient_base_value_gradient_"+arm]=torch.equal(a,b) and torch.equal(ga,gb)
        empty=dict(coords=np.empty((0,9,2),np.int64),labels=np.empty((0,9),np.float32),branch=np.empty(0,np.int32))
        e=section_extra(z,pack_sections([empty],(1,12,12)),arm)
        checks["empty_sections_zero_gradient_"+arm]=e.item()==0 and torch.count_nonzero(torch.autograd.grad(e,z)[0]).item()==0
        for code in range(16):
            z_np=transformed_mask(z.detach().numpy()[0,0],code).copy()
            target_np=transformed_mask(y.detach().numpy()[0,0],code).copy()
            c=transform_coords(coords,12,12,code)
            checks["D4_alignment_"+str(code)]=np.array_equal(target_np[c[:,:,0],c[:,:,1]],labels)
            meta=pack_sections([dict(sample,coords=c)],(1,12,12))
            transformed=torch.from_numpy(z_np)[None,None]
            checks["D4_loss_"+arm+"_"+str(code)]=torch.allclose(section_extra(z,packed,arm),section_extra(transformed,meta,arm),atol=1e-12,rtol=0)
    # Explicit synthetic geometry traps.
    mask=np.zeros((25,25),bool);mask[12,2:23]=1;path=np.column_stack((np.full(21,12),np.arange(2,23)))
    sections,counts=extract(mask,[(path,False)])
    checks["straight_vessel_has_sections"]=len(sections["branch"])>0
    checks["synthetic_center_and_background_ends"]=bool((sections["labels"][:,4]==1).all() and (sections["labels"][:,[0,-1]]==0).all())
    checks["all_invalid_inputs_rejected"]=True
    for bad in [dict(sample,coords=coords-100),dict(sample,labels=np.zeros_like(labels)),dict(sample,branch=np.array([-1,1]))]:
        try:pack_sections([bad],(1,12,12));checks["all_invalid_inputs_rejected"]=False
        except ValueError:pass
    if torch.cuda.is_available():
        zz=z.detach().float().cuda().requires_grad_(True);yy=y.float().cuda();mm=packed.to("cuda")
        for arm in ARMS:
            with torch.autocast("cuda",dtype=torch.float16):parts=SectionObjective(arm)(zz,yy,mm)
            grad=torch.autograd.grad(parts["total"],zz)[0]
            checks["CUDA_AMP_finite_"+arm]=all(torch.isfinite(v).item() for v in parts.values()) and bool(torch.isfinite(grad).all())
            checks["CPU_CUDA_extra_"+arm]=torch.allclose(section_extra(z.float(),packed,arm),parts["extra"].cpu(),rtol=2e-5,atol=2e-6)
    result=dict(status="PASS" if all(checks.values()) else "FAIL",checks=checks,optimizer_steps=0,training_epochs=0,
      limits="No real-data forward, no CUDA model timing, no training, no efficacy or novelty proof.")
    DEST.mkdir(exist_ok=True)
    with (DEST/"NUMERIC_CHECKS.json").open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(status=result["status"],checks=len(checks),failed=[k for k,v in checks.items() if not v])))
    if not all(checks.values()):raise RuntimeError("Numeric guard failed")

if __name__=="__main__":main()
