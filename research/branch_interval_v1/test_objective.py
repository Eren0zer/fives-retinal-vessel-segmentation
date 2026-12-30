"""Independent numerical and geometric checks; no real training."""
from pathlib import Path
import sys, unittest, math
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
import numpy as np
import torch
import torch.nn.functional as F
from research.branch_interval_v1.objective import (branch_risk,pack_paths,from_masks,
    transform_paths,clce_official_binary,ExperimentalObjective)
from utils.losses import CE_DiceLoss
from utils.soft_cldice import soft_skel
torch.set_num_threads(2)

def line(y,x,n):return np.column_stack((np.full(n,y),np.arange(x,x+n))).astype(np.int64)
def reference(z,images,w,rho,point=False):
    outputs=[]
    for image,paths in enumerate(images):
        branches=[]
        for coords,cyc in paths:
            e=np.logaddexp(0,-z[image,0,coords[:,0],coords[:,1]])
            n=len(e)
            if point:a=e
            elif n<w:a=np.array([e.mean()])
            elif cyc:a=np.array([e[np.arange(t,t+w)%n].mean() for t in range(n)])
            else:a=np.array([e[t:t+w].mean() for t in range(n-w+1)])
            k=max(1,math.ceil(rho*len(a)))
            branches.append(np.sort(a)[-k:].mean())
        outputs.append(np.mean(branches) if branches else 0.)
    return float(np.mean(outputs))

class ObjectiveChecks(unittest.TestCase):
    def setUp(self):torch.manual_seed(73)
    def test_reference_mixed_short_long_cycle_and_empty(self):
        ring=np.array([[3,5],[4,4],[5,3],[6,4],[7,5],[6,6],[5,7],[4,6]])
        images=[[(line(1,1,2),False),(line(9,1,12),False),(ring,True)],[],[(line(4,1,1),False)]]
        z=torch.randn(3,1,16,16,dtype=torch.double,requires_grad=True)
        packed=pack_paths(images,(3,16,16))
        for w in (1,4,8,16):
            for rho in (.25,1.):
                for kind in ('point','interval'):
                    value=branch_risk(z,packed,kind,w,rho)
                    self.assertAlmostEqual(value.item(),reference(z.detach().numpy(),images,w,rho,kind=='point'),places=12)
    def test_branch_and_image_weighting(self):
        images=[[(line(1,0,2),False),(line(3,0,20),False)],[(line(1,0,2),False)],[]]
        z=torch.zeros(3,1,24,24,dtype=torch.double)
        z[0,0,3,:]=-2
        expected=((np.log(2)+np.logaddexp(0,2))/2+np.log(2)+0)/3
        self.assertAlmostEqual(branch_risk(z,pack_paths(images,(3,24,24))).item(),expected,places=12)
    def test_reversal_and_cycle_start(self):
        ring=np.array([[3,5],[4,4],[5,3],[6,4],[7,5],[6,6],[5,7],[4,6]])
        for coords,cycle in [(line(10,1,13),False),(ring,True)]:
            z=torch.randn(1,1,16,16,dtype=torch.double)
            a=branch_risk(z,pack_paths([[(coords,cycle)]],(1,16,16)),window=4)
            b=branch_risk(z,pack_paths([[(coords[::-1],cycle)]],(1,16,16)),window=4)
            self.assertAlmostEqual(a.item(),b.item(),places=12)
            if cycle:
                c=branch_risk(z,pack_paths([[(np.roll(coords,3,axis=0),cycle)]],(1,16,16)),window=4)
                self.assertAlmostEqual(a.item(),c.item(),places=12)
    def test_all_16_geometry_codes(self):
        target=torch.zeros(1,1,20,20,dtype=torch.double)
        target[0,0,5,2:17]=1;target[0,0,3:15,12]=1
        z=torch.randn_like(target)
        pack=from_masks(target)
        # Recover canonical paths independently via index layout.
        paths=[]
        for row,n,cyc in zip(pack.indices,pack.lengths,pack.cycles):
            flat=row[:int(n)].numpy()
            paths.append((np.column_stack((flat//20,flat%20)),bool(cyc)))
        before=branch_risk(z,pack).item()
        for h in (False,True):
            for v in (False,True):
                for k in range(4):
                    zz=z;yy=target
                    if h:zz=zz.flip(3);yy=yy.flip(3)
                    if v:zz=zz.flip(2);yy=yy.flip(2)
                    zz=zz.rot90(k,(2,3));yy=yy.rot90(k,(2,3))
                    moved=pack_paths([transform_paths(paths,20,20,h,v,k)],(1,20,20))
                    self.assertTrue((yy.reshape(-1)[moved.indices]==1).all())
                    self.assertAlmostEqual(branch_risk(zz,moved).item(),before,places=11)
    def test_gradient_finite_difference(self):
        p=pack_paths([[(line(2,0,9),False)]],(1,12,12))
        z=torch.randn(1,1,12,12,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda a:branch_risk(a,p,window=4),z,fast_mode=True,atol=1e-5))
    def test_empty_and_extreme_logits(self):
        empty=pack_paths([[],[]],(2,8,8))
        z=torch.randn(2,1,8,8,requires_grad=True)
        value=branch_risk(z,empty);gradient=torch.autograd.grad(value,z)[0]
        self.assertEqual(value.item(),0);self.assertEqual(gradient.abs().sum().item(),0)
        pack=pack_paths([[(line(1,0,8),False)]],(1,8,8))
        for extreme in (-1000.,1000.):
            z=torch.full((1,1,8,8),extreme,requires_grad=True)
            loss=branch_risk(z,pack);grad=torch.autograd.grad(loss,z)[0]
            self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(grad).all())
    def test_gradient_support_and_sign(self):
        pack=pack_paths([[(line(1,0,12),False)]],(1,16,16))
        z=torch.randn(1,1,16,16,requires_grad=True)
        g=torch.autograd.grad(branch_risk(z,pack),z)[0]
        outside=g.clone();outside[0,0,1,:12]=0
        self.assertEqual(outside.abs().sum().item(),0)
        self.assertTrue((g<=0).all());self.assertGreater(g.abs().sum().item(),0)
    def test_window_one_matches_point(self):
        pack=pack_paths([[(line(1,0,12),False)]],(1,16,16))
        z=torch.randn(1,1,16,16,dtype=torch.double)
        self.assertAlmostEqual(branch_risk(z,pack,'interval',1).item(),branch_risk(z,pack,'point',1).item(),places=12)
    def test_zero_coefficient_matches_legacy(self):
        z=torch.randn(2,1,16,16);target=(torch.rand_like(z)>.8).float()
        expected=CE_DiceLoss().cpu()(z,target)
        for arm in ('baseline','clce','branch_point','branch_interval'):
            actual=ExperimentalObjective(arm,coefficient=0)(z,target)['total']
            self.assertTrue(torch.equal(actual,expected))
    def test_clce_two_channel_official_formula_and_gradient(self):
        z=torch.randn(2,1,12,12,dtype=torch.double,requires_grad=True)
        y=(torch.rand_like(z)>.75).double()
        two=torch.cat((torch.zeros_like(z),z),dim=1)
        onehot=torch.cat((1-y,y),dim=1)
        ce=F.cross_entropy(two,onehot,reduction='none')
        ref=(ce*soft_skel(onehot,3)[:,1]).mean()+(ce*soft_skel(two.softmax(1),3)[:,1]).mean()
        actual=clce_official_binary(z,y)
        self.assertAlmostEqual(actual.item(),ref.item(),places=12)
        self.assertTrue(torch.allclose(torch.autograd.grad(actual,z,retain_graph=True)[0],
                                      torch.autograd.grad(ref,z)[0],atol=1e-12,rtol=0))
        self.assertGreater(actual.item(),0)
    def test_clce_false_positive_gradient_present(self):
        z=torch.full((1,1,12,12),-2.,requires_grad=True)
        with torch.no_grad():z[0,0,6,:]=2.
        y=torch.zeros_like(z)
        g=torch.autograd.grad(clce_official_binary(z,y),z)[0]
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(g[0,0,6].abs().sum().item(),0)
    def test_invalid_metadata_rejected(self):
        for coords in [np.array([[-1,0]]),np.array([[1,1],[1,1]]),np.array([[0,0],[5,5]])]:
            with self.assertRaises(ValueError):pack_paths([[(coords,False)]],(1,8,8))
        with self.assertRaises(ValueError):ExperimentalObjective('not_a_method')
        with self.assertRaises(ValueError):ExperimentalObjective('branch_interval',coefficient=-1)

if __name__=='__main__':
    import argparse,json,time,hashlib
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    started=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ObjectiveChecks))
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',test_cases=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),elapsed_seconds=time.monotonic()-started,
        checks='Independent NumPy values;finite-difference autograd;all16 geometry codes;empty/short/circular paths;legacy equality;official clCE binary/two-channel value+gradient equality',
        training_epochs=0,optimizer_steps=0,source_files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('objective.py')]})
    with a.output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    raise SystemExit(0 if result.wasSuccessful() else 1)
