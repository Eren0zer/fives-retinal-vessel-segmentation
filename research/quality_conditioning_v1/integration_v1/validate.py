"""Synthetic CPU integration checks and an offline pilot preflight."""
import copy
import csv
import gc
import json
from pathlib import Path
import random
import tempfile
import time
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import torch
from torch import nn
from munch import Munch

from .contract import ROOT, source_manifest, file_sha, pilot_configuration
from .data_adapter import QualityFIVES, build_loaders
from .losses import QualityObjective
from .trainer_adapter import QualityTrainer
from .batch_audit import BatchAudit
from .pilot import initialized_model
from research.quality_conditioning_v1.prototype_v1.model import ModelOutput
from research.quality_conditioning_v1.prototype_v1.metadata import derive_contract
from utils.training_state import current_sources, reference_path, RunLock
from utils.losses import CE_DiceLoss
from utils import training_state


class TinyQualityModel(nn.Module):
    def __init__(self, arm='QP'):
        super().__init__()
        self.arm = arm
        self.encoder = nn.Conv2d(3, 2, 1)
        self.dropout = nn.Dropout2d(0.2)
        self.segmentation = nn.Conv2d(2, 1, 1)
        self.quality = nn.Linear(2, 3)
        self.gate = nn.Linear(3, 2, bias=False)
        with torch.no_grad():
            self.segmentation.bias.fill_(1.5)
            self.segmentation.weight.fill_(0.05)

    def forward_with_quality(self, image):
        features = self.dropout(self.encoder(image))
        quality = self.quality(features.mean((2, 3)))
        modulation = 1 + 0.1 * self.gate(quality.detach().sigmoid()).tanh()
        logits = self.segmentation(features * modulation[:, :, None, None])
        return ModelOutput(logits, quality)

    def forward(self, image):
        return self.forward_with_quality(image).segmentation_logits


class ExplodingLoader:
    def __init__(self, loader):
        self.loader = loader
        self.dataset = loader.dataset

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        iterator = iter(self.loader)
        yield next(iterator)
        raise OSError('Injected interrupted batch delivery')


class IntegrationChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='_quality_adapter_check_', dir=ROOT/'runs')
        self.root = Path(self.temporary.name).resolve()
        self.assertEqual(self.root.parent, (ROOT/'runs').resolve())
        self.assertTrue(self.root.name.startswith('_quality_adapter_check_'))
        self.addCleanup(self.clean)
        self.image_dir = self.root/'fixture/train/Original'
        self.mask_dir = self.root/'fixture/train/Ground truth'
        self.image_dir.mkdir(parents=True)
        self.mask_dir.mkdir()
        self.names = [f'{i:02d}_N.png' for i in range(10)]
        rows = []
        self.arrays = {}
        for number, name in enumerate(self.names):
            grid = np.indices((32,32))
            image = np.stack([(grid[0]*7 + number*3)%256, (grid[1]*5 + number)%256,
                              (grid[0]+grid[1]+number*9)%256], axis=-1).astype(np.uint8)
            mask = (((grid[0] + grid[1])%3)==0).astype(np.uint8)*255
            self.assertTrue(cv2.imwrite(str(self.image_dir/name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)))
            self.assertTrue(cv2.imwrite(str(self.mask_dir/name), mask))
            self.arrays[name] = (image, mask)
            rows.append(dict(split='train', file=name,
                             IC=str(number%2), Blur=str((number//2)%2), LC=str((number//4)%2)))
        self.contract = derive_contract(rows, self.names[:8], self.names[8:], expected_counts=(8,2))
        self.rows = rows

    def clean(self):
        gc.collect()
        if self.root.parent != (ROOT/'runs').resolve() or not self.root.name.startswith('_quality_adapter_check_'):
            raise RuntimeError('Unexpected fixture cleanup target')
        self.temporary.cleanup()

    def config(self, name, workers=0):
        return Munch.fromDict({
            'seed':23, 'random_seed':55, 'save_dir':str(self.root/name),
            'dataset':{'type':'QUALITY_SYNTHETIC','path':str(self.image_dir.parent.parent)},
            'model':{'type':'TinyQualityModel','args':{}}, 'loss':{'type':'CE_DiceLoss','args':{}},
            'optimizer':{'type':'Adam','args':{'lr':0.0001,'weight_decay':0.00001}},
            'lr_scheduler':{'type':'CosineAnnealingLR','args':{'T_max':70}},
            'epochs':3,'save_period':2,'val_per_epochs':1,'amp':False,'size':32,
            'batch_size':2,'num_workers':workers,'threshold':0.5,'clahe':False,'tta':False,
            'quality':{'version':'quality_adapter_v1','arm':'QP','execution_kind':'synthetic',
                       'training_gate':'synthetic_check','loss_weight':0.1,'rho':0.1,
                       'priors':list(self.contract.priors),
                       'positive_weights':list(self.contract.positive_weights),
                       'source_sha256':source_manifest(),'base_source_sha256':current_sources(ROOT)},
        })

    def dataset(self, cfg):
        return QualityFIVES(cfg,[str(self.image_dir/n) for n in self.names],
                            [str(self.mask_dir/n) for n in self.names],self.contract)

    def trainer(self, cfg, resume=None, exploding=False, initialization_seed=23):
        random.seed(initialization_seed)
        np.random.seed(initialization_seed)
        torch.manual_seed(initialization_seed)
        model = TinyQualityModel()
        fit, val = build_loaders(cfg,self.dataset(cfg),pin_memory=False)
        if exploding:
            fit = ExplodingLoader(fit)
        return QualityTrainer(model,cfg,self.contract,fit,val,'cpu',resume=resume)

    def pointer(self, cfg):
        return Path(cfg.save_dir)/'QUALITY_SYNTHETIC/CE_DiceLoss/resume.json'

    def state(self, cfg):
        pointer=json.loads(self.pointer(cfg).read_text())
        path=reference_path(self.pointer(cfg).parent,pointer['last'])
        self.assertEqual(file_sha(path),pointer['last']['sha256'])
        return torch.load(path,map_location='cpu',weights_only=False)

    def equal_nested(self, left, right):
        if torch.is_tensor(left):
            self.assertTrue(torch.equal(left,right))
        elif isinstance(left,np.ndarray):
            np.testing.assert_array_equal(left,right)
        elif isinstance(left,dict):
            self.assertEqual(set(left),set(right))
            for key in left:self.equal_nested(left[key],right[key])
        elif isinstance(left,(tuple,list)):
            self.assertEqual(len(left),len(right))
            for a,b in zip(left,right):self.equal_nested(a,b)
        else:self.assertEqual(left,right)

    def test_01_dataset_alignment_and_partition_before_pixel_access(self):
        cfg=self.config('data')
        dataset=self.dataset(cfg)
        torch.manual_seed(19)
        batch=dataset[0]
        image,mask=self.arrays[self.names[0]]
        expected_image=torch.from_numpy(np.transpose(image/255.,(2,0,1)).astype(np.float32))
        expected_mask=torch.from_numpy((mask/255.).astype(np.float32)[None])
        code=batch['geometry']
        for dimension,flag in [(2,code%2),(1,(code//2)%2)]:
            if flag:
                expected_image=torch.flip(expected_image,[dimension])
                expected_mask=torch.flip(expected_mask,[dimension])
        expected_image=torch.rot90(expected_image,code//4,[1,2])
        expected_mask=torch.rot90(expected_mask,code//4,[1,2])
        self.assertTrue(torch.equal(batch['image'],expected_image))
        self.assertTrue(torch.equal(batch['mask'],expected_mask))
        self.assertEqual(tuple(batch['quality'].tolist()),self.contract.target(self.names[0],'fit'))
        with patch('cv2.imread',side_effect=AssertionError('Unexpected pixel access')):
            with self.assertRaises(ValueError):dataset[8]

    def test_02_loader_order_and_geometry_match_between_arms(self):
        traces=[]
        for arm in ('A2','QH','QC','QP'):
            cfg=self.config('data_'+arm)
            cfg.quality.arm=arm
            torch.manual_seed(23)
            fit,val=build_loaders(cfg,self.dataset(cfg),pin_memory=False)
            audit=BatchAudit(self.contract.fit_names)
            for batch in fit:audit.add(batch)
            trace=audit.finish()
            traces.append(trace)
            self.assertEqual(len(list(val)),1)
            self.assertEqual(fit.dataset.mode,'train')
            self.assertEqual(val.dataset.mode,'val')
        self.assertTrue(all(trace==traces[0] for trace in traces))
        audit=BatchAudit(self.contract.fit_names)
        audit.add({'file':[self.names[0]]*8,'geometry':torch.zeros(8,dtype=torch.long)})
        with self.assertRaises(ValueError):audit.finish()

    def test_03_segmentation_loss_matches_existing_CE_Dice(self):
        logits=torch.linspace(-2,2,32).reshape(2,1,4,4)
        target=(torch.arange(32).reshape(2,1,4,4)%3==0).float()
        objective=QualityObjective(self.contract.positive_weights)
        actual=objective(ModelOutput(logits,None),target,torch.zeros(2,3))
        expected=CE_DiceLoss()(logits,target)
        torch.testing.assert_close(actual.segmentation,expected,rtol=0,atol=0)
        torch.testing.assert_close(actual.total,expected,rtol=0,atol=0)
        self.assertEqual(actual.quality.item(),0)
        quality=torch.tensor([[0.2,-0.4,0.8],[-0.2,0.4,-0.8]],requires_grad=True)
        parts=objective(ModelOutput(logits,quality),target,torch.tensor([[1.,0.,1.],[0.,1.,0.]]))
        self.assertGreater(parts.quality.item(),0)
        parts.total.backward()
        self.assertGreater(quality.grad.abs().sum().item(),0)

    def test_04_optimizer_scheduler_rng_and_history_resume_exactly(self):
        full=self.config('full')
        self.trainer(full).train()
        interrupted=self.config('interrupted')
        self.trainer(interrupted).train(stop_after_epoch=1)
        self.trainer(interrupted,resume=self.pointer(interrupted),initialization_seed=999).train()
        left,right=self.state(full),self.state(interrupted)
        for key in ('state_dict','optimizer','lr_scheduler','amp_scaler','rng','loaders',
                    'optimizer_step_counters','metrics_history','best_f1','best_epoch'):
            self.equal_nested(left[key],right[key])
        self.assertEqual(left['optimizer_step_counters']['totals'],
                         {'attempts':12,'successful_updates':12,'amp_skipped':0})
        self.assertEqual(left['best_epoch'],1)
        self.assertEqual([row['epoch'] for row in left['metrics_history']],[1,2,3])
        self.assertTrue(all(len(row['geometry_sha256'])==64 for row in left['metrics_history']))
        self.assertTrue((self.pointer(full).parent/'checkpoint-best.pth').is_file())
        self.assertTrue((self.pointer(full).parent/'checkpoint-epoch3.pth').is_file())

    def test_05_partial_epoch_cannot_publish_commit(self):
        cfg=self.config('partial')
        with self.assertRaises(OSError):self.trainer(cfg,exploding=True).train()
        self.assertFalse(self.pointer(cfg).exists())
        self.assertFalse((Path(cfg.save_dir)/'optimizer_steps.csv').exists())
        self.assertFalse((self.pointer(cfg).parent/'checkpoint-best.pth').exists())

    def test_06_pointer_publish_failure_recovers_from_previous_commit(self):
        cfg=self.config('publish_failure')
        self.trainer(cfg).train(stop_after_epoch=1)
        original=self.pointer(cfg).read_bytes()
        resumed=self.trainer(cfg,resume=self.pointer(cfg))
        actual_atomic_json=training_state.atomic_json
        def fail_pointer(path,value):
            if Path(path).name=='resume.json':raise OSError('Injected pointer publication failure')
            actual_atomic_json(path,value)
        with patch.object(training_state,'atomic_json',side_effect=fail_pointer):
            with self.assertRaises(OSError):resumed.train()
        self.assertEqual(self.pointer(cfg).read_bytes(),original)
        self.trainer(cfg,resume=self.pointer(cfg)).train()
        self.assertEqual(self.state(cfg)['epoch'],3)
        self.assertEqual(self.state(cfg)['optimizer_step_counters']['totals']['attempts'],12)

    def test_07_corrupted_payload_and_csv_are_rejected(self):
        cfg=self.config('corrupted')
        self.trainer(cfg).train(stop_after_epoch=1)
        pointer=json.loads(self.pointer(cfg).read_text())
        payload=reference_path(self.pointer(cfg).parent,pointer['last'])
        data=payload.read_bytes()
        payload.write_bytes(data[:-1]+bytes([data[-1]^1]))
        with self.assertRaises(ValueError):self.trainer(cfg,resume=self.pointer(cfg))
        cfg2=self.config('csv_corrupted')
        self.trainer(cfg2).train(stop_after_epoch=1)
        path=Path(cfg2.save_dir)/'optimizer_steps.csv'
        path.write_text(path.read_text().replace('1,4,4,4,0','1,4,4,3,1'),encoding='utf-8')
        with self.assertRaises(ValueError):self.trainer(cfg2,resume=self.pointer(cfg2))

    def test_08_source_existing_path_and_lock_guards(self):
        changed=self.config('source_change')
        first=next(iter(changed.quality.source_sha256))
        changed.quality.source_sha256[first]='0'*64
        with self.assertRaises(ValueError):self.trainer(changed)
        self.assertFalse(Path(changed.save_dir).exists())
        cfg=self.config('locked')
        active=self.trainer(cfg)
        try:
            with self.assertRaises(RuntimeError):RunLock(cfg.save_dir)
            with self.assertRaises(FileExistsError):self.trainer(cfg)
        finally:
            active.writer.close()
            active.optimizer_counters.close()
            active.run_lock.close()

    def test_09_two_worker_continuation_matches_uninterrupted(self):
        full=self.config('worker_full',workers=2)
        full.epochs=2
        self.trainer(full).train()
        resumed=self.config('worker_resumed',workers=2)
        resumed.epochs=2
        self.trainer(resumed).train(stop_after_epoch=1)
        self.trainer(resumed,resume=self.pointer(resumed),initialization_seed=999).train()
        left,right=self.state(full),self.state(resumed)
        for key in ('state_dict','optimizer','metrics_history','rng','loaders'):
            self.equal_nested(left[key],right[key])

    def test_10_missing_quality_class_is_exported_and_resumable(self):
        for row in self.rows[8:]:row['IC']='1'
        self.contract=derive_contract(self.rows,self.names[:8],self.names[8:],expected_counts=(8,2))
        cfg=self.config('missing_class')
        self.trainer(cfg).train(stop_after_epoch=1)
        self.trainer(cfg,resume=self.pointer(cfg)).train()
        row=self.state(cfg)['metrics_history'][0]
        self.assertEqual(row['quality_IC_balanced_accuracy'],'')
        self.assertEqual(row['quality_IC_positive_support'],0)
        self.assertEqual(row['quality_IC_negative_support'],2)

    def test_11_local_pretrained_factory_and_pilot_prepare_are_offline(self):
        cfg=Munch.fromDict(pilot_configuration('QP',23,
              ROOT/'runs/Q_quality_conditioning_v1/pilot/QP/seed23_readiness_candidate'))
        self.assertEqual((cfg.size,cfg.batch_size,cfg.num_workers,cfg.epochs),(512,4,2,2))
        self.assertEqual(cfg.quality.training_gate,'preparation_only')
        with patch('torch.hub.load_state_dict_from_url',side_effect=AssertionError('Download forbidden')):
            model=initialized_model(cfg)
        expected=torch.load(cfg.quality.initialization.path,map_location='cpu',weights_only=True)
        self.assertTrue(torch.equal(model.model.encoder.conv1.weight,expected['conv1.weight']))
        self.assertEqual(model.initialization_sha256,cfg.quality.initialization.sha256)
        self.assertEqual(model.added_parameter_count(),21891)
        self.assertFalse(Path(cfg.save_dir).exists())
        # Check the complete base state against SMP's normal ImageNet construction.
        import segmentation_models_pytorch as smp
        torch.manual_seed(23)
        with patch('torch.utils.model_zoo.load_url', side_effect=lambda *a,**k: torch.load(
                cfg.quality.initialization.path,map_location='cpu',weights_only=True)):
            reference=smp.Unet(encoder_name='resnet34',encoder_weights='imagenet',
                               in_channels=3,classes=1,activation=None)
        reference_rng=torch.get_rng_state().clone()
        torch.manual_seed(23)
        checked=initialized_model(cfg)
        self.assertTrue(torch.equal(reference_rng,torch.get_rng_state()))
        for key,value in reference.state_dict().items():
            self.assertTrue(torch.equal(value,checked.model.state_dict()[key]),key)

    def test_12_windows_resource_sample_and_mocked_CUDA_telemetry(self):
        from .resources import windows_memory_sample,ResourceProbe
        sample=windows_memory_sample()
        self.assertGreater(sample['physical_ram_bytes'],sample['available_ram_bytes'])
        self.assertGreater(sample['parent_working_set_bytes'],0)
        self.assertGreater(sample['commit_limit_bytes'],0)
        with patch('torch.cuda.reset_peak_memory_stats'), patch('torch.cuda.synchronize'), \
             patch('torch.cuda.max_memory_allocated',return_value=1234), \
             patch('torch.cuda.max_memory_reserved',return_value=5678):
            probe=ResourceProbe()
            probe.observe()
            result=probe.summary()
        self.assertEqual(result['peak_cuda_allocated_bytes'],1234)
        self.assertGreater(result['observed_minimum_available_ram_bytes'],0)
        self.assertGreater(result['parent_lifetime_peak_working_set_bytes'],0)

    def test_13_execution_gate_rejects_prepared_or_wrong_budget_before_run_creation(self):
        from .contract import verify_execution
        cfg=self.config('bad_gate')
        cfg.quality.execution_kind='pilot'
        cfg.quality.training_gate='preparation_only'
        with self.assertRaises(ValueError):verify_execution(cfg,TinyQualityModel(),'cpu')
        cfg.quality.training_gate='explicit_training_authorization'
        with self.assertRaises(ValueError):verify_execution(cfg,TinyQualityModel(),'cuda')
        self.assertFalse(Path(cfg.save_dir).exists())


def main():
    import sys
    from research.final_eval_v1.common import verify_plan
    if len(sys.argv)!=2:raise SystemExit('Pass a new JSON result path')
    destination=Path(sys.argv[1]).resolve()
    allowed=Path(__file__).resolve().parent
    if not destination.is_relative_to(allowed) or destination.exists():
        raise SystemExit('Result path must be new and within integration_v1')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    verify_plan()
    protected=[ROOT/'artifacts/final_preparation_v1/PLAN.json',ROOT/'artifacts/final_preparation_v1/REGISTRY.json',
               ROOT/'artifacts/final_evaluation_v1/analysis198/report.json',ROOT/'artifacts/final_evaluation_v1/analysis200/report.json']
    before={str(path):file_sha(path) for path in protected}
    started=time.perf_counter()
    with patch('torch.cuda.is_available',return_value=False):
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(IntegrationChecks))
    verify_plan()
    if before!={str(path):file_sha(path) for path in protected}:
        raise RuntimeError('Protected artifact changed')
    report={'status':'PASS' if result.wasSuccessful() else 'FAIL',
            'tests_run':result.testsRun,'seconds':time.perf_counter()-started,
            'failures':[str(test) for test,_ in result.failures],
            'errors':[str(test) for test,_ in result.errors],
            'source_sha256':source_manifest(),'protected_artifacts':before,
            'CPU_only':True,'synthetic_pixels_only':True,'real_FIVES_pixels_read':False,
            'GPU_pilot_run':False,'full_training_run':False,'official_test_run':False,
            'CPU_optimizer_scheduler_RNG_checkpoint_tested':True,
            'CUDA_AMP_scaler_tested':False,'Windows_two_worker_tested':True,
            'frozen_99_sources_and_registry':'PASS'}
    with destination.open('x',encoding='utf-8') as stream:json.dump(report,stream,indent=2,ensure_ascii=False)
    print(json.dumps({key:report[key] for key in ('status','tests_run','seconds','GPU_pilot_run')}))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__=='__main__':
    main()
