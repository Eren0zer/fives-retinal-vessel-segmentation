"""Small config/entry/cache controls; no FIVES images or model training."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from munch import Munch
from ruamel.yaml import YAML

import contract as c
import runtime as rt
import train as entry
from sampling import sha_file


class EntryChecks(unittest.TestCase):
    def setUp(self):
        base=c.ROOT/'artifacts/synthetic_checks';base.mkdir(exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(prefix='ec_',dir=base);self.root=Path(self.temp.name)
        self.assertTrue(self.root.resolve().is_relative_to(base.resolve()));self.addCleanup(self.temp.cleanup)

    def config(self):
        return c.configuration('E1',23,'protocol',{'runtime.py':'source'},{'weights_sha256':'weights'})

    def test_three_by_three_configs_share_base_method_and_separate_destinations(self):
        configs=[c.configuration(a,s,'protocol',{'runtime.py':'source'}, {}) for a in c.ARMS for s in c.SEEDS]
        self.assertEqual(len({cfg['save_dir'] for cfg in configs}),9)
        for cfg in configs:
            self.assertEqual(cfg['model'],{'type':'Unet','args':{}})
            self.assertEqual(cfg['loss'],{'type':'CE_DiceLoss','args':{}})
            self.assertEqual((cfg['size'],cfg['batch_size'],cfg['epochs'],cfg['random_seed']),(512,4,70,55))
            self.assertEqual(cfg['lr_scheduler']['args']['T_max'],70)
            self.assertEqual(cfg['e_training_gate'],'preparation_only');self.assertFalse(cfg['tta'])
            self.assertNotIn('quality_weight',cfg);self.assertNotIn('quality_aug',cfg)

    def test_unknown_arms_seeds_and_gates_rejected(self):
        for arm,seed,gate in (('E',23,'preparation_only'),('E1',55,'preparation_only'),('E1',23,'implicit')):
            with self.assertRaises(ValueError):c.configuration(arm,seed,'p',{}, {},gate)

    def test_default_entry_never_builds_trainer_or_creates_run(self):
        path=self.root/'config.yaml'
        with path.open('x') as stream:YAML().dump(self.config(),stream)
        with patch.object(entry.contract,'preflight',return_value={}) as check, \
             patch.object(entry.torch.cuda,'is_available',return_value=True), \
             patch.object(entry.torch.cuda,'get_device_name',return_value='synthetic GPU'), \
             patch.object(entry.runtime,'trainer_components') as make,contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(entry.main(['--config',str(path)]),0)
            check.assert_called_once();make.assert_not_called()
        self.assertEqual(list(self.root.iterdir()),[path])

    def test_failed_preflight_blocks_explicit_long_action_before_model(self):
        path=self.root/'config.yaml'
        with path.open('x') as stream:YAML().dump(self.config(),stream)
        with patch.object(entry.contract,'preflight',side_effect=ValueError('broken contract')), \
             patch.object(entry.runtime,'trainer_components') as make:
            with self.assertRaisesRegex(ValueError,'broken contract'):
                entry.main(['--config',str(path),'--start-training70'])
            make.assert_not_called()

    def test_original_entry_cannot_silently_ignore_E_interventions(self):
        import train_baseline
        cfg=Munch(self.config());cfg.save_dir=str(self.root/'runs/legacy_must_refuse')
        with patch.object(rt.run_safety,'ROOT',self.root),patch.object(train_baseline,'seed_torch'), \
             patch.object(train_baseline.logger,'info'),patch.object(train_baseline,'get_instance') as model:
            with self.assertRaises(NotImplementedError):train_baseline.main(cfg)
            model.assert_not_called()
        self.assertFalse(Path(cfg.save_dir).exists())

    def test_changed_external_runtime_source_blocks(self):
        proto=self.root/'protocol.json';proto.write_text('{}')
        source=self.root/'runtime.py';source.write_text('# frozen source')
        cfg=dict(dataset={'type':'FIVES_E_factorial_v1'},e_protocol_file=str(proto),e_protocol_sha256=sha_file(proto),
                 e_runtime_sources={'runtime.py':sha_file(source)})
        with patch.object(rt,'ROOT',self.root):
            rt.verify_sources(cfg);source.write_text('# changed source')
            with self.assertRaisesRegex(ValueError,'source changed'):rt.verify_sources(cfg)


if __name__=='__main__':unittest.main(verbosity=2)
