"""Synthetic CPU checks plus pinned train/val metadata checks. No training."""
import gc
import io
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch
import torch
import torch.nn.functional as F
from .model import QualityUNet
from .metadata import derive_contract, load_frozen_contract

ROOT = Path(__file__).resolve().parents[3]
torch.set_num_threads(2)

class PrototypeChecks(unittest.TestCase):
    def tearDown(self):
        gc.collect()

    def make(self, arm):
        torch.manual_seed(23)
        return QualityUNet(arm, quality_priors=(0.2,0.15,0.05) if arm=='QC' else None).eval()

    def sample(self):
        return torch.rand(2,3,64,64, generator=torch.Generator().manual_seed(37))

    def test_01_offline_output_and_parameter_contract(self):
        with patch('torch.hub.load_state_dict_from_url', side_effect=AssertionError('Network forbidden')):
            for arm,count in [('A2',0),('QH',16515),('QC',21891),('QP',21891)]:
                model=self.make(arm)
                with torch.no_grad(): output=model.forward_with_quality(self.sample())
                self.assertEqual(tuple(output.segmentation_logits.shape),(2,1,64,64))
                self.assertTrue(torch.isfinite(output.segmentation_logits).all())
                self.assertEqual(model.added_parameter_count(),count)
                if arm=='A2': self.assertIsNone(output.quality_logits)
                else:self.assertEqual(tuple(output.quality_logits.shape),(2,3))
                del model,output

    def test_02_base_initialization_and_rng_are_matched(self):
        baseline=self.make('A2')
        rng=torch.get_rng_state().clone()
        for arm in ('QH','QC','QP'):
            model=self.make(arm)
            self.assertTrue(torch.equal(torch.get_rng_state(),rng))
            for key,value in baseline.model.state_dict().items():
                self.assertTrue(torch.equal(value,model.model.state_dict()[key]),key)
            del model

    def test_03_forward_identity_and_zero_gate_identity(self):
        baseline=self.make('A2'); image=self.sample()
        with torch.no_grad():
            expected=baseline.model(image)
            self.assertTrue(torch.equal(expected,baseline(image)))
            for arm in ('QH','QC','QP'):
                model=self.make(arm)
                self.assertTrue(torch.equal(expected,model(image)),arm)
                model.quality_head[-1].bias.add_(20)
                self.assertTrue(torch.equal(expected,model(image)),arm)
                del model

    def test_04_segmentation_detaches_quality_but_auxiliary_learns(self):
        model=self.make('QP')
        # Nonzero maps test stop-gradient beyond the trivial zero-gate case.
        with torch.no_grad():
            for layer in list(model.gamma_maps)+list(model.beta_maps):layer.weight.fill_(0.02)
        output=model.forward_with_quality(self.sample())
        seg=F.binary_cross_entropy_with_logits(output.segmentation_logits,
             torch.zeros_like(output.segmentation_logits))
        direct=torch.autograd.grad(seg,output.quality_logits,allow_unused=True,retain_graph=True)[0]
        self.assertIsNone(direct)
        targets=torch.tensor([[1.,0.,1.],[0.,1.,0.]])
        auxiliary=F.binary_cross_entropy_with_logits(output.quality_logits,targets)
        (seg+0.1*auxiliary).backward()
        for parameter in [model.quality_head[-1].weight,model.gamma_maps[0].weight,model.model.encoder.conv1.weight]:
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(),0)

    def test_05_predicted_vs_static_condition_is_not_label_input(self):
        image=self.sample()
        for arm in ('QC','QP'):
            model=self.make(arm)
            with torch.no_grad():
                for layer in list(model.gamma_maps)+list(model.beta_maps):layer.weight.fill_(0.05)
                before=model(image)
                model.quality_head[-1].bias.add_(8)
                after=model(image)
            self.assertEqual(torch.equal(before,after),arm=='QC')
            with self.assertRaises(TypeError):model(image,torch.ones(2,3))
            del model

    def test_06_state_roundtrip_and_explicit_buffers(self):
        model=self.make('QC'); image=self.sample()
        with torch.no_grad():
            model.gamma_maps[0].weight.fill_(0.03)
            expected=model(image)
        stream=io.BytesIO();torch.save(model.state_dict(),stream);stream.seek(0)
        restored=self.make('QC')
        restored.load_state_dict(torch.load(stream,map_location='cpu',weights_only=True),strict=True)
        with torch.no_grad():self.assertTrue(torch.equal(expected,restored(image)))
        self.assertTrue(torch.equal(model.quality_priors,restored.quality_priors))
        self.assertIn('quality_priors',restored.state_dict())

    def rows(self):
        return [dict(split='train',file=n,IC=str(a),Blur=str(b),LC=str(c))
                for n,a,b,c in [('a.png',0,1,0),('b.png',1,0,1),('c.png',0,0,1),('d.png',1,1,0)]]

    def contract(self,rows):return derive_contract(rows,['a.png','b.png'],['c.png','d.png'],expected_counts=(2,2))

    def test_07_split_qualified_join_and_fit_only_statistics(self):
        rows=self.rows();expected=self.contract(rows)
        changed=rows+[dict(split='test',file='a.png',IC='invalid',Blur='invalid',LC='invalid')]
        observed=self.contract(changed)
        self.assertEqual(expected,observed)
        changed=self.rows()
        for row in changed[2:]:row.update(IC='1',Blur='1',LC='1')
        validation_changed=self.contract(changed)
        self.assertEqual(expected.priors,validation_changed.priors)
        self.assertEqual(expected.positive_weights,validation_changed.positive_weights)
        self.assertEqual(expected.target('a.png','fit'),(1,0,1))
        with self.assertRaises(ValueError):expected.target('c.png','fit')
        with self.assertRaises(ValueError):expected.target('a.png','test')

    def test_08_invalid_metadata_and_model_inputs_fail_closed(self):
        rows=self.rows()
        for invalid in [rows+[rows[0]],rows[:-1],rows+[dict(split='train',file='x.png',IC='1',Blur='1',LC='1')]]:
            with self.assertRaises(ValueError):self.contract(invalid)
        invalid=self.rows();invalid[0]['LC']='2'
        with self.assertRaises(ValueError):self.contract(invalid)
        with self.assertRaises(ValueError):derive_contract(rows,['a.png','a.png'],['c.png','d.png'],expected_counts=(2,2))
        with self.assertRaises(ValueError):derive_contract(rows,['a.png','b.png'],['a.png','d.png'],expected_counts=(2,2))
        for kwargs in [dict(arm='bad'),dict(arm='QC'),dict(arm='QC',quality_priors=[-1,0,1]),dict(arm='QP',rho=2),dict(arm='QP',encoder_weights='imagenet')]:
            with self.assertRaises(ValueError):QualityUNet(**kwargs)

    def test_09_pinned_real_metadata_only(self):
        contract=load_frozen_contract(ROOT)
        self.assertEqual((len(contract.fit_names),len(contract.val_names)),(480,120))
        self.assertEqual(contract.bad_counts,(89,66,16))
        self.assertEqual(contract.good_counts,(391,414,464))
        self.assertEqual(contract.target(contract.fit_names[0],'fit'),contract.defects[contract.fit_names[0]])

def main():
    if len(sys.argv)!=2:raise SystemExit('Pass a NEW JSON result path')
    destination=Path(sys.argv[1]).resolve()
    allowed=Path(__file__).resolve().parent
    if not destination.is_relative_to(allowed) or destination.exists():
        raise SystemExit('Result must be a new file inside the prototype directory')
    from research.final_eval_v1.common import verify_plan,sha
    frozen=verify_plan()
    protect=[ROOT/'artifacts/final_preparation_v1/PLAN.json',ROOT/'artifacts/final_preparation_v1/REGISTRY.json',
      ROOT/'artifacts/final_evaluation_v1/analysis198/report.json',ROOT/'artifacts/final_evaluation_v1/analysis200/report.json']
    before={str(p):sha(p) for p in protect}
    started=time.perf_counter()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PrototypeChecks))
    verify_plan()
    if before!={str(p):sha(p) for p in protect}:raise RuntimeError('Protected file changed')
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,
      failures=[str(t) for t,_ in result.failures],errors=[str(t) for t,_ in result.errors],
      seconds=time.perf_counter()-started,device='CPU',synthetic_image_shape=[2,3,64,64],
      pretrained_weights_loaded=False,real_image_or_mask_pixels_read=False,
      metadata_only_real_files=['data/quality.csv','data/splits/A_raw_seed23_split55/split.json','train.csv','val.csv'],
      full_training_or_official_test=False,optimizer_state_roundtrip_tested=False,
      parameter_counts=dict(A2=0,QH=16515,QC=21891,QP=21891),
      frozen_plan_and_99_sources='PASS',protected_before=before,
      source_files={p.name:sha(p) for p in sorted(allowed.glob('*.py'))},
      limitations=['CPU synthetic correctness only; no 512 CUDA AMP/worker/memory pilot',
      'No dataset/trainer/transactional checkpoint adapter implemented yet',
      'No full optimizer/scaler/RNG/source-checked training checkpoint roundtrip',
      'No scientific benefit or novelty established; no full training authorization'])
    with destination.open('x',encoding='utf-8') as stream:json.dump(report,stream,indent=2,ensure_ascii=False)
    print(json.dumps({k:report[k] for k in ['status','tests_run','seconds','device','full_training_or_official_test']},ensure_ascii=False))
    raise SystemExit(0 if result.wasSuccessful() else 1)

if __name__=='__main__':main()
