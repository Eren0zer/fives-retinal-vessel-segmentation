"""Synthetic warning-release and launch controls. No real training or FIVES access."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmark'));sys.path.insert(0,str(ROOT/'scripts'))
import test_d_fov_v3_production as fixtures
from utils import d_fov_v3_provenance as d
from utils.d_fov_v3_reviewed_data import verify_dataset
from utils.data_provenance import verify_transformed
from utils.split_manifest import file_sha256
import start_d_seed23 as launch


class ReviewReleaseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):fixtures.DProductionChecks.setUpClass()
    @classmethod
    def tearDownClass(cls):fixtures.DProductionChecks.tearDownClass()

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='D_review_synthetic_');self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);f=fixtures.DProductionChecks
        self.dest=self.root/'prepared';shutil.copytree(f.baseline,self.dest)
        self.meta_path=self.dest/'train/preprocessing.json'
        meta=json.loads(self.meta_path.read_text());self.val=next(r['file'] for r in f.rows if r['file'] not in f.fit)
        meta['files'][self.val]['fov_trace']['raw_boundary_p90_px512']=9.
        meta['pending_validation_FOV_review']={self.val:['RAW_BOUNDARY_INCONSISTENT']}
        self.meta_path.write_text(json.dumps(meta),encoding='utf-8')
        self.evidence_file=self.root/'input_review.txt';self.evidence_file.write_text('synthetic fixed-input review')
        record=meta['files'][self.val]
        self.release=dict(schema_version=1,method=d.METHOD,training_authorized=False,
            preprocessing_manifest_sha256=file_sha256(self.meta_path),producer_transform=meta['transform'],
            original_pending_validation_FOV_review=meta['pending_validation_FOV_review'],
            evidence_sha256={str(self.evidence_file):file_sha256(self.evidence_file)},
            reviewed_validation={self.val:dict(reviewed_flags=['RAW_BOUNDARY_INCONSISTENT'],
                FOV_mask_sha256=record['fov_trace']['mask_sha256'],source_image_sha256=record['raw_image_sha256'],
                produced_image_sha256=record['image_sha256'],parameters_changed=False,GT_used=False,
                model_performance_used=False,outcome='conditional acceptance of fixed FOV candidate; synthetic fixture')})
        self.release_path=self.root/'release.json'
        self.cfg=copy.deepcopy(f.reference);self.cfg.update(preprocessing_id=d.METHOD,preprocessing_spec=d.recipe(),
            preprocessing_qc_decision_sha256=f.evidence['decision_sha256'],d_training_gate='explicit_training_authorization',
            d_fov_v3_review_release=str(self.release_path))
        self.save_release()
        for p in (patch.object(d,'ROOT',self.root),patch.object(d,'qc_evidence',return_value=f.evidence),
                  patch.object(d,'fit_fov_hashes',return_value=(f.fit,f.evidence))):
            p.start();self.addCleanup(p.stop)

    def save_release(self):
        self.release_path.write_text(json.dumps(self.release),encoding='utf-8')
        self.cfg['d_fov_v3_review_release_sha256']=file_sha256(self.release_path)

    def paths(self):
        return sorted((self.dest/'train/Original').glob('*.png')),sorted((self.dest/'train/Ground truth').glob('*.png'))

    def verify(self,cfg=None,**kwargs):
        return verify_dataset(*self.paths(),fixtures.DProductionChecks.rows,cfg or self.cfg,**kwargs)

    def test_reviewed_warning_is_bound_without_rewriting_the_manifest(self):
        before=self.meta_path.read_bytes();result=self.verify()
        self.assertEqual(result['reviewed_validation_FOV'],[self.val])
        self.assertEqual(result['original_pending_validation_FOV_review'],{self.val:['RAW_BOUNDARY_INCONSISTENT']})
        self.assertEqual(self.meta_path.read_bytes(),before)

    def test_review_is_not_a_training_authorization(self):
        cfg=copy.deepcopy(self.cfg);cfg['d_training_gate']='preprocessing_only'
        with self.assertRaisesRegex(ValueError,'preparation-only'):
            verify_transformed(*self.paths(),fixtures.DProductionChecks.rows,cfg)
        self.assertEqual(self.verify(cfg,require_training_authorization=False)['n_images'],5)

    def test_review_for_another_mask_cannot_release_the_warning(self):
        self.release['reviewed_validation'][self.val]['FOV_mask_sha256']='different';self.save_release()
        with self.assertRaisesRegex(ValueError,'does not match'):self.verify()

    def test_failed_geometry_cannot_be_manually_whitelisted(self):
        meta=json.loads(self.meta_path.read_text());meta['files'][self.val]['fov_trace']['geometry_pass']=False
        self.meta_path.write_text(json.dumps(meta));self.release['preprocessing_manifest_sha256']=file_sha256(self.meta_path);self.save_release()
        with self.assertRaisesRegex(ValueError,'Failed/unverified'):self.verify()

    def test_a_pending_warning_cannot_be_silently_deleted(self):
        meta=json.loads(self.meta_path.read_text());meta['pending_validation_FOV_review']={}
        self.meta_path.write_text(json.dumps(meta));self.release['preprocessing_manifest_sha256']=file_sha256(self.meta_path)
        self.release['original_pending_validation_FOV_review']={};self.release['reviewed_validation']={};self.save_release()
        with self.assertRaisesRegex(ValueError,'unreviewed validation FOV'):self.verify()

    def test_changed_review_evidence_is_rejected(self):
        self.evidence_file.write_text('changed')
        with self.assertRaisesRegex(ValueError,'evidence changed'):self.verify()

    def test_official_test_remains_disabled(self):
        with self.assertRaisesRegex(ValueError,'official-test'):self.verify(split='test')

    def test_launch_default_does_not_create_config_or_start_child(self):
        with patch.object(sys,'argv',['start_d_seed23']),patch.object(launch,'preflight',return_value=(self.cfg,{})), \
             patch.object(launch,'write_training_config') as write,patch.object(launch.subprocess,'call') as call, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launch.main(),0);write.assert_not_called();call.assert_not_called()

    def test_existing_run_check_precedes_training_config_creation(self):
        cfg=copy.deepcopy(self.cfg);cfg['d_training_gate']='preprocessing_only';path=self.root/'train.yaml'
        with patch.object(launch,'TRAIN_CONFIG',path),patch.object(launch,'check_request',side_effect=FileExistsError('existing run')):
            with self.assertRaises(FileExistsError):launch.write_training_config(cfg)
        self.assertFalse(path.exists())

    def test_explicit_start_branch_only_uses_a_mock_child_and_temp_config(self):
        cfg=copy.deepcopy(self.cfg);cfg['d_training_gate']='preprocessing_only';before=copy.deepcopy(cfg);path=self.root/'train.yaml'
        cfg['save_dir']=str(self.root/'benchmark'/'..'/'runs'/'D_illum_gamma_fov_v3'/'seed23')
        before=copy.deepcopy(cfg)
        with patch.object(sys,'argv',['start_d_seed23','--start-training70']), \
             patch.object(launch,'preflight',return_value=(cfg,{})),patch.object(launch,'TRAIN_CONFIG',path), \
             patch.object(launch,'check_request'),patch.object(launch.subprocess,'call',return_value=0) as call, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launch.main(),0)
        self.assertTrue(path.is_file());self.assertEqual(cfg,before)
        self.assertIn('run_pilot.py',call.call_args.args[0][3]);self.assertEqual(call.call_count,1)
        command=call.call_args.args[0]
        destination=command[command.index('--save-dir')+1]
        self.assertTrue(Path(destination).is_absolute())
        self.assertNotIn('..',Path(destination).parts)
        self.assertEqual(destination,os.path.normpath(cfg['save_dir']))


if __name__=='__main__':
    result=unittest.main(verbosity=2,exit=False).result
    print('D REVIEW/LAUNCH SAFETY CHECKS: '+('PASS' if result.wasSuccessful() else 'FAIL'))
    print('Temporary synthetic PNGs only; training child mocked; no FIVES images, checkpoints or model training.')
    sys.exit(0 if result.wasSuccessful() else 1)
