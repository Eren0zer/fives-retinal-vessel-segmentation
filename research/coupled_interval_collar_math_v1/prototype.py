"""CPU mathematical prototype only; not wired to any training runner."""
from pathlib import Path
import sys,json,hashlib,math
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/coupled_interval_collar_math_v1_2026-11-29'
def losses(z,fg_windows,bg_windows,rho=.25,mode='coupled'):
 if mode not in ('coupled','decoupled','positive_only'):raise ValueError('Unknown prototype mode')
 if not 0<rho<=1 or len(fg_windows)!=len(bg_windows) or not fg_windows:raise ValueError('Bad window list')
 pos=torch.stack([torch.nn.functional.softplus(-z[list(ix)]).mean() for ix in fg_windows])
 bg=torch.stack([torch.nn.functional.softplus(z[list(ix)]).mean() if ix else z.sum()*0 for ix in bg_windows])
 k=max(1,math.ceil(rho*len(pos)))
 selected=torch.argsort(pos.detach(),descending=True,stable=True)[:k]
 positive=pos[selected].mean()
 if mode=='positive_only':return positive
 if mode=='coupled':return positive+bg[selected].mean()
 # Same geometry and class normalization; independently select the k worst background windows.
 independent=torch.argsort(bg.detach(),descending=True,stable=True)[:k]
 return positive+bg[independent].mean()
def independent(z,fg,bg,rho,mode):
 sp=lambda a:np.logaddexp(0,a)
 a=np.array([sp(-z[list(x)]).mean() for x in fg])
 b=np.array([sp(z[list(x)]).mean() if len(x) else 0 for x in bg])
 k=max(1,math.ceil(rho*len(a)));sel=np.argsort(-a,kind='stable')[:k]
 return float(a[sel].mean()+(0 if mode=='positive_only' else b[sel].mean() if mode=='coupled' else np.sort(b)[-k:].mean()))
def main():
 assert not OUT.exists();torch.set_num_threads(2);OUT.mkdir()
 z=torch.tensor([-2.,-1.6,1.7,2.,-1.1,-1.2,1.5,1.8],dtype=torch.float64,requires_grad=True)
 fg=[(0,1),(2,3)];bg=[(4,5),(6,7)]
 values={};maximum=0
 for mode in ('positive_only','coupled','decoupled'):
  value=losses(z,fg,bg,.5,mode);ref=independent(z.detach().numpy(),fg,bg,.5,mode)
  assert abs(float(value.detach())-ref)<1e-12
  grad=torch.autograd.grad(value,z)[0].numpy();fd=[]
  for j in range(len(z)):
   a=z.detach().numpy().copy();b=a.copy();a[j]+=1e-5;b[j]-=1e-5
   fd.append((independent(a,fg,bg,.5,mode)-independent(b,fg,bg,.5,mode))/2e-5)
  maximum=max(maximum,float(np.max(np.abs(grad-np.array(fd)))))
  assert np.max(np.abs(grad-np.array(fd)))<1e-8
  values[mode]=float(value.detach())
 g=torch.autograd.grad(losses(z,fg,bg,.5,'coupled'),z)[0]
 assert (g[[0,1]]<0).all() and (g[[4,5]]>0).all() and (g[[2,3,6,7]]==0).all()
 assert values['coupled']!=values['decoupled']
 # Per-class mean does not multiply risk when background points are duplicated.
 dup=[x+x for x in bg]
 assert abs(float((losses(z,fg,bg,.5)-losses(z,fg,dup,.5)).detach()))<1e-12
 # Foreground and background set supervision constrains absolute scores; ranking constrains differences.
 oldrank=torch.nn.functional.softplus(1+z[4]-z[0])
 shiftedrank=torch.nn.functional.softplus(1+(z[4]+.8)-(z[0]+.8))
 assert abs(float((oldrank-shiftedrank).detach()))<1e-12
 assert abs(float((losses(z+.8,fg,bg,.5)-losses(z,fg,bg,.5)).detach()))>1e-5
 # Empty collars retain positive risk without invalid means; absent branches return zero in future adapter.
 empty=[(),()]
 assert abs(float((losses(z,fg,empty,.5)-losses(z,fg,empty,.5,'positive_only')).detach()))<1e-12
 extreme=torch.tensor([-100.,-90.,90.,100.,-90.,-100.,100.,90.],dtype=torch.float64,requires_grad=True)
 e=losses(extreme,fg,bg,.5);eg=torch.autograd.grad(e,extreme)[0];assert torch.isfinite(e) and torch.isfinite(eg).all()
 result=dict(status='PASS',cases=['NumPy independent values3modes','finite difference all8logits3modes','selected FG/BG gradient signs','coupled vs decoupled not identical','BG class-size normalization','absolute-score vs relative-ranking distinction','empty collar','finite extreme logits'],
 max_finite_difference_error=maximum,toy_losses=values,device='CPU',new_training_runs=0,optimizer_steps=0,model_forward_passes=0,
 not_validated=['full512 loader and collar assignment','all16 spatial transformations','fit-only coefficient calibration','AMP/GPU resource feasibility','training/checkpoint integration','Dice gain','global novelty'],
 limitations='Direct logit gradient signs do not guarantee parameter-update precision or Dice under shared network; coupling can ignore unrelated hard BG regions; baseBCE remains necessary.',
 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 with (OUT/'CPU_CHECKS.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
