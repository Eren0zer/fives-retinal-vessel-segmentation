"""Bounded CPU checks for the new architecture; workers import stdlib only."""
import argparse
import json
from pathlib import Path


def run_checks(output):
    import copy
    import gc
    import io
    import random
    import subprocess
    import sys
    import time
    import unittest
    from unittest.mock import patch
    import numpy as np
    import torch
    import torch.nn.functional as F
    import segmentation_models_pytorch as smp
    from munch import Munch
    from research.final_eval_v1.common import read,write,sha,fresh,require
    from research.quality_conditioning_v1.integration_v1.validate import (
        IntegrationChecks,TinyQualityModel,ExplodingLoader)
    from research.quality_conditioning_v1.integration_v1.data_adapter import build_loaders
    from research.quality_conditioning_v1.prototype_v1.model import ModelOutput
    from research.quality_conditioning_v1.full_v1.contract import (
        execution_sources as main_sources,PROTOCOL,HERE as MAIN)
    from research.quality_conditioning_v1.full_v1.lineage import inspect_state
    from .contract import (ROOT,HERE,ARMS,SEEDS,configuration,verify_configuration,
                           verify_runtime_sources,verify_design,execution_sources)
    from .model import QualityUnetPlusPlus
    from .training import ArchitectureTrainer,initialized_model
    from . import training,lineage,contract as local_contract

    class FixtureModel(TinyQualityModel):
        def forward_with_quality(self,image):
            features=self.dropout(self.encoder(image))
            quality=None if self.arm=='A2' else self.quality(features.mean((2,3)))
            if quality is not None:
                features=features*(1+.1*self.gate(quality.detach().sigmoid()).tanh())[:,:,None,None]
            return ModelOutput(self.segmentation(features),quality)

    class Checks(IntegrationChecks):
        def config(self,name,workers=0):
            cfg=super().config(name,workers)
            cfg.quality.update(execution_sources=main_sources(),
                phase2_protocol_sha256=sha(PROTOCOL/'PROTOCOL.json'),
                phase2_freeze_sha256=sha(PROTOCOL/'FREEZE.json'),
                architecture_execution_sources=execution_sources(),
                architecture_plan_sha256=sha(HERE/'PLAN.json'),
                architecture_freeze_sha256=sha(HERE/'FREEZE.json'))
            return cfg

        def trainer(self,cfg,resume=None,exploding=False,initialization_seed=23):
            random.seed(initialization_seed);np.random.seed(initialization_seed)
            torch.manual_seed(initialization_seed)
            model=TinyQualityModel()
            fit,val=build_loaders(cfg,self.dataset(cfg),pin_memory=False)
            if exploding:
                fit=ExplodingLoader(fit)
            return ArchitectureTrainer(model,cfg,self.contract,fit,val,'cpu',resume=resume)

        def make(self,arm):
            torch.manual_seed(23)
            return QualityUnetPlusPlus(arm).eval()

        def sample(self):
            return torch.rand(2,3,64,64,generator=torch.Generator().manual_seed(37))

        def test_arch_01_base_pair_RNG_and_normal_SMP_path(self):
            cfg=configuration('A2',23)
            with patch('torch.utils.model_zoo.load_url',side_effect=lambda *a,**k:
                       torch.load(cfg['quality']['initialization']['path'],map_location='cpu',weights_only=True)):
                torch.manual_seed(23)
                reference=smp.UnetPlusPlus(encoder_name='resnet34',encoder_weights='imagenet',
                    in_channels=3,classes=1,activation=None)
            rng=torch.get_rng_state().clone()
            digests=[]
            for arm in ARMS:
                torch.manual_seed(23)
                with patch('torch.hub.load_state_dict_from_url',side_effect=AssertionError('Network forbidden')):
                    model=initialized_model(configuration(arm,23))
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                for key,value in reference.state_dict().items():
                    self.assertTrue(torch.equal(value,model.model.state_dict()[key]),key)
                self.assertEqual(model.added_parameter_count(),0 if arm=='A2' else 21891)
                digests.append(model.base_initialization_sha256)
                del model
                gc.collect()
            self.assertEqual(len(set(digests)),1)

        def test_arch_02_zero_gate_identity_single_output_and_shapes(self):
            baseline=self.make('A2');image=self.sample()
            with torch.no_grad():
                expected=baseline.model(image)
                self.assertTrue(torch.equal(expected,baseline(image)))
                model=self.make('QP')
                output=model.forward_with_quality(image)
                self.assertEqual(tuple(output.segmentation_logits.shape),(2,1,64,64))
                self.assertEqual(tuple(output.quality_logits.shape),(2,3))
                self.assertTrue(torch.equal(expected,output.segmentation_logits))
                model.quality_head[-1].bias.add_(20)
                self.assertTrue(torch.equal(expected,model(image)))
                self.assertTrue(torch.isfinite(output.segmentation_logits).all())

        def test_arch_03_detached_condition_and_nonzero_learnable_gradients(self):
            model=self.make('QP')
            with torch.no_grad():
                for layer in list(model.gamma_maps)+list(model.beta_maps):
                    layer.weight.fill_(.02)
            output=model.forward_with_quality(self.sample())
            seg=F.binary_cross_entropy_with_logits(output.segmentation_logits,torch.zeros_like(output.segmentation_logits))
            self.assertIsNone(torch.autograd.grad(seg,output.quality_logits,allow_unused=True,retain_graph=True)[0])
            auxiliary=F.binary_cross_entropy_with_logits(output.quality_logits,torch.tensor([[1.,0.,1.],[0.,1.,0.]]))
            (seg+.1*auxiliary).backward()
            for p in [model.quality_head[-1].weight,model.model.encoder.conv1.weight,
                      model.model.segmentation_head[0].weight]+[l.weight for l in list(model.gamma_maps)+list(model.beta_maps)]:
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.abs().sum().item(),0)

        def test_arch_04_condition_perturbation_and_no_label_input(self):
            model=self.make('QP');image=self.sample()
            with torch.no_grad():
                for layer in list(model.gamma_maps)+list(model.beta_maps):
                    layer.weight.fill_(.05)
                before=model(image)
                model.quality_head[-1].bias.add_(8)
                self.assertFalse(torch.equal(before,model(image)))
            with self.assertRaises(TypeError):
                model(image,torch.ones(2,3))
            for kwargs in ({'arm':'QC'},{'arm':'QH'},{'arm':'QP','rho':.2},
                           {'arm':'QP','encoder_weights':'imagenet'}):
                with self.assertRaises(ValueError):
                    QualityUnetPlusPlus(**kwargs)

        def test_arch_05_strict_state_roundtrip(self):
            model=self.make('QP');image=self.sample()
            with torch.no_grad():
                model.gamma_maps[0].weight.fill_(.03)
                expected=model(image)
            buffer=io.BytesIO();torch.save(model.state_dict(),buffer);buffer.seek(0)
            restored=self.make('QP')
            restored.load_state_dict(torch.load(buffer,map_location='cpu',weights_only=True),strict=True)
            with torch.no_grad():
                self.assertTrue(torch.equal(expected,restored(image)))
            with self.assertRaises(RuntimeError):
                self.make('A2').load_state_dict(model.state_dict(),strict=True)

        def test_arch_06_exact_matrix_and_configuration_mutation_rejection(self):
            paths=[]
            for seed in SEEDS:
                for arm in ARMS:
                    cfg=configuration(arm,seed)
                    verify_configuration(cfg)
                    self.assertEqual((cfg['epochs'],cfg['size'],cfg['batch_size'],cfg['num_workers']),(70,512,4,2))
                    self.assertFalse(Path(cfg['save_dir']).exists())
                    paths.append(cfg['save_dir'])
            self.assertEqual(len(set(paths)),6)
            for field,value in [('epochs',69),('batch_size',2),('seed',19),('tta',True),
                                ('model',{'type':'QualityUNet','args':{}}),('save_dir',str(ROOT/'runs/A_raw/seed23'))]:
                cfg=configuration('QP',23);cfg[field]=value
                with self.assertRaises((ValueError,KeyError)):
                    verify_configuration(cfg)
            cfg=configuration('QP',23)
            cfg['quality']['training_gate']='explicit_training_authorization'
            with self.assertRaises(ValueError):verify_configuration(cfg)
            verify_configuration(cfg,authorized=True)
            for arm in ARMS:
                pilot=configuration(arm,23,'pilot')
                self.assertEqual(pilot['epochs'],2)
                self.assertNotEqual(pilot['save_dir'],configuration(arm,23)['save_dir'])
            with self.assertRaises(ValueError):configuration('QP',7,'pilot')

        def test_arch_07_all_source_layers_fail_closed(self):
            for key in ('architecture_execution_sources','execution_sources','source_sha256','base_source_sha256'):
                cfg=configuration('QP',23)
                first=next(iter(cfg['quality'][key]))
                cfg['quality'][key][first]='0'*64
                with self.assertRaises(ValueError):verify_runtime_sources(cfg)

        def test_arch_08_actual_constructor_wiring_and_fresh_start_gate(self):
            from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
            cfg=Munch.fromDict(configuration('QP',23))
            model=TinyQualityModel();model.architecture='UnetPlusPlus'
            model.initialization_sha256=cfg.quality.initialization.sha256
            with patch.object(training,'ResourceProbe'),patch.object(training,'QualityObjective'), \
                 patch.object(training.Trainer,'__init__',return_value=None) as parent:
                with self.assertRaises(ValueError):
                    ArchitectureTrainer(model,cfg,load_frozen_contract(ROOT),range(120),range(30),'cuda')
                parent.assert_not_called()
                cfg.quality.training_gate='explicit_training_authorization'
                ArchitectureTrainer(model,cfg,load_frozen_contract(ROOT),range(120),range(30),'cuda')
                parent.assert_called_once()
                with self.assertRaises(ValueError):
                    ArchitectureTrainer(model,cfg,load_frozen_contract(ROOT),range(120),range(30),'cuda',resume='forbidden')
            self.assertFalse(Path(cfg.save_dir).exists())

        def test_arch_09_preflight_reserves_and_readiness_purpose(self):
            cfg=configuration('QP',23,'pilot')
            sample={'available_ram_bytes':2*1024**3,'available_commit_bytes':4*1024**3}
            with patch.object(training,'require_readiness') as ready, \
                 patch.object(training,'windows_memory_sample',return_value=sample), \
                 patch('torch.cuda.is_available',return_value=True), \
                 patch('torch.cuda.mem_get_info',return_value=(3*1024**3,6*1024**3)):
                self.assertEqual(len(training.preflight(cfg)['reserve_warnings']),2)
                ready.assert_called_once_with('pilot')
                with patch('torch.cuda.mem_get_info',return_value=(1024**3,6*1024**3)):
                    with self.assertRaises(ValueError):training.preflight(cfg)
                with patch('torch.cuda.is_available',return_value=False):
                    with self.assertRaises(ValueError):training.preflight(cfg)
            with patch.object(local_contract,'read',return_value={'status':'FAIL','source_files':execution_sources()}):
                with self.assertRaises(ValueError):local_contract.require_readiness('full')

        def test_arch_10_windows_entry_import_and_explicit_actions(self):
            module='research.quality_conditioning_v1.architecture_validation_v1.entry'
            code=f"import runpy,sys;runpy.run_module('{module}',run_name='worker_import_probe');assert 'torch' not in sys.modules;print('lightweight')"
            process=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,capture_output=True,text=True,check=True)
            self.assertIn('lightweight',process.stdout)
            process=subprocess.run([sys.executable,'-B','-m',module],cwd=ROOT,capture_output=True,text=True)
            self.assertNotEqual(process.returncode,0)

        def test_arch_11_both_arms_commit_matched_traces_and_quality_diagnostics(self):
            traces=[]
            for arm in ARMS:
                cfg=self.config('pair_'+arm);cfg.quality.arm=arm;cfg.model.type='FixtureModel'
                torch.manual_seed(23);model=FixtureModel(arm)
                fit,val=build_loaders(cfg,self.dataset(cfg),pin_memory=False)
                ArchitectureTrainer(model,cfg,self.contract,fit,val,'cpu').train()
                state=self.state(cfg)
                inspect_state(state,cfg,planned=4,draws=8)
                traces.append([(r['draw_order_sha256'],r['geometry_sha256']) for r in state['metrics_history']])
                if arm=='A2':
                    self.assertEqual(state['metrics_history'][-1]['train_quality_loss'],0)
                    self.assertNotIn('quality_IC_AUROC',state['metrics_history'][-1])
                else:
                    self.assertIn('quality_IC_AUROC',state['metrics_history'][-1])
            self.assertEqual(traces[0],traces[1])

        def test_arch_12_completion_CSV_alias_and_summary_audit(self):
            cfg=self.config('completion');self.trainer(cfg).train()
            with patch.object(lineage,'verify_configuration'),patch.object(lineage,'inspect_state',
                side_effect=lambda s,c,**kw:inspect_state(s,c,planned=4,draws=8)):
                record=lineage.completed_run(cfg.save_dir,require_summary=False)
                self.assertEqual(record['optimizer_totals']['attempts'],12)
                with self.assertRaises(FileNotFoundError):lineage.completed_run(cfg.save_dir)
                pointer=read(self.pointer(cfg))
                write(Path(cfg.save_dir)/'training_summary.json',dict(status='NORMAL_COMPLETION',normal_exit=0,
                    last_epoch=3,optimizer_step_totals=record['optimizer_totals'],
                    best_epoch=record['best_epoch'],best_validation_F1=record['best_validation_F1'],
                    checkpoint_hashes={k:pointer[k]['sha256'] for k in ('last','best')},elapsed_seconds=1.))
                lineage.completed_run(cfg.save_dir)
                csv=Path(cfg.save_dir)/'val_metrics.csv';before=csv.read_bytes()
                csv.write_bytes(b'\n'.join(before.splitlines()[:-1])+b'\n')
                with self.assertRaises(ValueError):lineage.completed_run(cfg.save_dir)
                csv.write_bytes(before)
                alias=self.pointer(cfg).parent/'checkpoint-best.pth';alias.write_bytes(b'changed')
                with self.assertRaises(ValueError):lineage.completed_run(cfg.save_dir)

        def test_arch_13_six_run_pairing_rejects_missing_and_mismatch(self):
            trace=[dict(epoch=i,draws=480,draw_order_sha256='1'*64,geometry_sha256='2'*64) for i in range(1,71)]
            records=[dict(arm=a,seed=s,traces=copy.deepcopy(trace)) for s in SEEDS for a in ARMS]
            lineage.verify_pairing(records)
            with self.assertRaises(ValueError):lineage.verify_pairing(records[:-1])
            records[1]['traces'][0]['geometry_sha256']='3'*64
            with self.assertRaises(ValueError):lineage.verify_pairing(records)

    output=Path(output).resolve()
    require(output.parent==HERE and not output.exists(), 'Result must be a new architecture JSON')
    torch.set_num_threads(2)
    verify_design()
    before=read(MAIN/'PREPARATION_FREEZE.json')['files'].copy()
    for path in [ROOT/'artifacts/final_evaluation_v1/analysis198/report.json',
                 ROOT/'artifacts/final_evaluation_v1/analysis200/report.json',
                 ROOT/'artifacts/quality_conditioning_v1/full_v1/analysis_FIVES198/report.json',
                 ROOT/'artifacts/quality_conditioning_v1/full_v1/analysis_FIVES200/report.json',
                 ROOT/'artifacts/quality_conditioning_v1/full_v1/analysis_HRF/report.json',
                 ROOT/'operations/phase2_evaluation_v1/independent_verification.json']:
        before[str(path)]=sha(path)
    fresh(before)
    names=[name for name in unittest.defaultTestLoader.getTestCaseNames(Checks) if name.startswith('test_arch_') or
           name.split('_')[1] in ('01','02','03','04','05','06','07','08','09','10')]
    suite=unittest.TestSuite(Checks(name) for name in names)
    started=time.perf_counter()
    with patch('torch.cuda.is_available',return_value=False):
        result=unittest.TextTestRunner(verbosity=2).run(suite)
    fresh(before);verify_design()
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,
        elapsed_seconds=time.perf_counter()-started,test_names=names,
        failures=[dict(test=str(t),traceback=trace) for t,trace in result.failures],
        errors=[dict(test=str(t),traceback=trace) for t,trace in result.errors],
        source_files=execution_sources(),protected_files=before,CPU_only=True,
        real_image_pixels_read=False,synthetic_transactional_training=True,
        offline_pretrained_U_netplusplus_reference_checked=True,
        full_training_started=False,new_test_inference=False,
        limitations=['CPU tests do not establish512/batch4 CUDA feasibility',
                     'Synthetic checkpoint tests use tiny models; real U-Net++ gradients/state separately checked',
                     'Production fresh-start constructor delegates to mocked base initializer in one wiring test'])
    write(output,report)
    print(json.dumps({k:report[k] for k in ('status','tests_run','elapsed_seconds')}))
    if not result.wasSuccessful():raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('output')
    args=parser.parse_args();run_checks(args.output)


if __name__=='__main__':
    main()
