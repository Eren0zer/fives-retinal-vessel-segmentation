"""Synthetic 1D arithmetic audit only. No torch, images, models or training."""
import itertools
import json
import random
from pathlib import Path

def cumsum(values):
    result=[]
    total=0.0
    for value in values:
        total+=value
        result.append(total)
    return result

def section_loss(prediction, target):
    if len(prediction)!=len(target) or not prediction or sum(target)<=0:
        raise ValueError("Matched nonempty vectors and positive target mass required")
    error=[a-b for a,b in zip(prediction,target)]
    return (sum(map(abs,cumsum(error)))+sum(map(abs,cumsum(error[::-1]))))/(2*len(error)*sum(target))

def run():
    target=[0.0,0,0,0,1,0,0,0,0]
    cases={
      "perfect":target,
      "missing":[0.0]*9,
      "one_step_shift":[0,0,0,0,0,1,0,0,0],
      "three_step_shift":[0,0,0,0,0,0,0,1,0],
      "dilation":[0,0,0,1,1,1,0,0,0],
      "remote_extra":[1,0,0,0,1,0,0,0,0]}
    examples={name:{"loss":section_loss(p,target),"point_L1":sum(abs(a-b) for a,b in zip(p,target))} for name,p in cases.items()}
    rng=random.Random(42)
    errors=[]
    for _ in range(1000):
        p=[rng.random() for _ in range(9)]
        y=[float(rng.random()>.7) for _ in range(9)]
        if not sum(y): y[4]=1.0
        errors.append(abs(section_loss(p,y)-section_loss(p[::-1],y[::-1])))
    count=0
    nonnegative=True
    zero_exact=True
    for y in itertools.product((0.0,1.0),repeat=5):
        if not sum(y): continue
        for p in itertools.product((0.0,1.0),repeat=5):
            value=section_loss(p,y)
            nonnegative &= value>=0
            zero_exact &= ((value==0)==(p==y))
            count+=1
    p=[.05]*9
    p[4]=.2
    h=1e-6
    gradients=[]
    for i in range(9):
        a=p.copy()
        b=p.copy()
        a[i]+=h
        b[i]-=h
        gradients.append((section_loss(a,target)-section_loss(b,target))/(2*h))
    return {
      "scope":"Synthetic one-dimensional arithmetic only; no model/data loading; no training/inference",
      "examples":examples,
      "reversal_1000_max_abs_error":max(errors),
      "binary_exhaustive_pairs":count,
      "nonnegative":nonnegative,
      "zero_iff_exact_match":zero_exact,
      "finite_difference_gradient":gradients,
      "warning":"Some background derivatives are negative. No precision guarantee. Global BCE and matched controls are necessary.",
      "not_checked":["PyTorch autograd","AMP/CUDA","real cross-section geometry","model optimization","Dice benefit","novelty proof"]
    }

if __name__=="__main__":
    result=run()
    Path(__file__).with_name("MATH_CHECKS.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
