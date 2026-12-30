"""Tiny temporary circular PNGs only; no FIVES images, models or checkpoints."""
import contextlib
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmark'));sys.path.insert(0,str(ROOT/'scripts'))
from utils import d_fov_v3_provenance as d
from utils.data_provenance import recipe,transform_identity,verify_transformed,verify_training_data
from utils.split_manifest import file_sha256,manifest_indices
import preprocess_d_fov_v3 as writer


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


class DProductionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix='D_V3_production_synthetic_')
        cls.base=Path(cls.temp.name);cls.raw=cls.base/'raw';cls.split=cls.base/'split55';cls.split.mkdir()
        for kind in ('Original','Ground truth'):(cls.raw/'train'/kind).mkdir(parents=True)
        yy,xx=np.ogrid[:256,:256];circle=(xx-127.5)**2+(yy-127.5)**2<=125**2
        cls.rows=[];masks={}
        for i in range(5):
            name=f'{i}_N.png';bgr=np.zeros((256,256,3),np.uint8);bgr[circle]=(25+i,50+i,100+i*3)
            gt=np.zeros(circle.shape,np.uint8);gt[50:100+i,120+i:123+i]=255
            ip=cls.raw/'train/Original'/name;mp=cls.raw/'train/Ground truth'/name
            assert cv2.imwrite(str(ip),bgr) and cv2.imwrite(str(mp),gt)
            cls.rows.append(dict(file=name,original_index=i,image_sha256=file_sha256(ip),mask_sha256=file_sha256(mp),
                image_md5=hashlib.md5(ip.read_bytes()).hexdigest(),mask_md5=hashlib.md5(mp.read_bytes()).hexdigest()))
            fov,trace=d.candidate().detect_fov(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));assert trace['geometry_pass']
            masks[name]=trace['mask_sha256']
        indices=list(range(5));np.random.RandomState(55).shuffle(indices)
        write_csv(cls.split/'dataset_order.csv',cls.rows)
        write_csv(cls.split/'train.csv',[dict(file=cls.rows[i]['file']) for i in indices[1:]])
        write_csv(cls.split/'val.csv',[dict(file=cls.rows[indices[0]]['file'])])
        meta=dict(schema_version=1,split_seed=55,counts=dict(train=4,val=1),
            train_duplicate_groups=dict(image=[],mask=[]),files={n:dict(sha256=file_sha256(cls.split/n))
            for n in ('dataset_order.csv','train.csv','val.csv')})
        (cls.split/'split.json').write_text(json.dumps(meta),encoding='utf-8')
        cls.reference=dict(split_manifest=str(cls.split),split_manifest_sha256=file_sha256(cls.split/'split.json'),
                           random_seed=55,preprocessing_id='raw',clahe=False)
        cls.fit={cls.rows[i]['file']:masks[cls.rows[i]['file']] for i in indices[1:]}
        cls.evidence=dict(decision_sha256='synthetic-preparation-record',GT_report_status='BLOCKED_GT_REVIEW',
                          GT_policy='original GT retained; synthetic fixture')
        cls.baseline=cls.base/'prepared_baseline'
        with patch.object(writer,'qc_evidence',return_value=cls.evidence),contextlib.redirect_stdout(io.StringIO()):
            writer.prepare(cls.raw,cls.baseline,cls.reference,expected_count=5,fit_hashes=cls.fit,
                           evidence=cls.evidence,workers=0)

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def setUp(self):
        self.temp2=tempfile.TemporaryDirectory(prefix='D_V3_check_');self.addCleanup(self.temp2.cleanup)
        self.root=Path(self.temp2.name);self.dest=self.root/'prepared';shutil.copytree(self.baseline,self.dest)
        self.cfg=copy.deepcopy(self.reference);self.cfg.update(preprocessing_id=d.METHOD,preprocessing_spec=recipe(d.METHOD),
            preprocessing_qc_decision_sha256=self.evidence['decision_sha256'],
            d_training_gate='explicit_training_authorization')  # Synthetic verifier fixture, no training is run.
        self.patches=[patch.object(d,'qc_evidence',return_value=self.evidence),
                      patch.object(d,'fit_fov_hashes',return_value=(self.fit,self.evidence)),
                      patch.object(writer,'qc_evidence',return_value=self.evidence)]
        for p in self.patches:p.start();self.addCleanup(p.stop)

    def paths(self,dest=None):
        folder=(dest or self.dest)/'train'
        return sorted((folder/'Original').glob('*.png')),sorted((folder/'Ground truth').glob('*.png'))

    def verify(self,cfg=None,dest=None,split='train'):
        return verify_transformed(*self.paths(dest),self.rows,cfg or self.cfg,split=split)

    def change_meta(self,callback):
        path=self.dest/'train/preprocessing.json';meta=json.loads(path.read_text());callback(meta)
        path.write_text(json.dumps(meta),encoding='utf-8')

    def create(self,path,workers=0,fit=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return writer.prepare(self.raw,path,self.reference,expected_count=5,fit_hashes=self.fit if fit is None else fit,
                                  evidence=self.evidence,workers=workers)

    def test_pipeline_binds_data_identity_without_changing_partition(self):
        images,masks=self.paths();cfg=copy.deepcopy(self.cfg)
        self.assertEqual(manifest_indices(images,masks,cfg),
            manifest_indices(sorted((self.raw/'train/Original').glob('*.png')),
                             sorted((self.raw/'train/Ground truth').glob('*.png')),copy.deepcopy(self.reference)))
        self.assertEqual(cfg['dataset_provenance']['recipe']['method'],d.METHOD)
        self.assertEqual(cfg['dataset_provenance']['n_images'],5)

    def test_preparation_config_and_official_test_path_are_blocked(self):
        cfg=copy.deepcopy(self.cfg);cfg['d_training_gate']='preprocessing_only'
        with self.assertRaisesRegex(ValueError,'preparation-only'):self.verify(cfg)
        with self.assertRaisesRegex(ValueError,'official-test'):self.verify(split='test')

    def test_copied_masks_are_independent_and_byte_identical(self):
        _,masks=self.paths()
        raw=self.raw/'train/Ground truth'/masks[0].name;before=raw.read_bytes()
        self.assertEqual(masks[0].read_bytes(),before)
        masks[0].write_bytes(b'changed copied mask')
        self.assertEqual(raw.read_bytes(),before)
        with self.assertRaisesRegex(ValueError,'content changed'):self.verify()

    def test_image_tampering_is_rejected(self):
        self.paths()[0][0].write_bytes(b'changed image')
        with self.assertRaisesRegex(ValueError,'content changed'):self.verify()

    def test_fit_fov_trace_must_match_the_reviewed_mask(self):
        name=next(iter(self.fit))
        self.change_meta(lambda m:m['files'][name]['fov_trace'].update(mask_sha256='changed'))
        with self.assertRaisesRegex(ValueError,'Fit480 FOV differs'):self.verify()

    def test_pending_validation_review_and_tampered_pending_list_block(self):
        val=next(r['file'] for r in self.rows if r['file'] not in self.fit)
        self.change_meta(lambda m:m.update(pending_validation_FOV_review={val:['RAW_BOUNDARY_INCONSISTENT']}))
        with self.assertRaisesRegex(ValueError,'Unreviewed validation FOV'):self.verify()
        def alter(m):
            m['pending_validation_FOV_review']={};m['files'][val]['fov_trace']['raw_boundary_p90_px512']=20.
        self.change_meta(alter)
        with self.assertRaisesRegex(ValueError,'Unreviewed new validation FOV'):self.verify()

    def test_recipe_parameters_cannot_silently_drift(self):
        spec=recipe(d.METHOD);spec['parameters']['illumination']['gamma']=.9
        with self.assertRaisesRegex(ValueError,'frozen'):recipe(d.METHOD,**spec['parameters'])
        cfg=copy.deepcopy(self.cfg);cfg['clahe']=True
        with self.assertRaisesRegex(ValueError,'double-transform'):self.verify(cfg)

    def test_legacy_transform_identity_is_unchanged(self):
        original='34545573dba5702bc0bbbb1bb1ecd7700bfa8a19fc4d503f68b43d5585cfa083'
        self.assertEqual(transform_identity()['transform_code_sha256'],original)
        self.assertEqual(recipe('lab_clahe'),dict(method='lab_clahe',parameters=dict(clip=2.,tile=8)))
        self.assertEqual(recipe('green_clahe'),dict(method='green_clahe',parameters=dict(clip=2.,tile=8)))
        self.assertNotEqual(transform_identity(),transform_identity(d.METHOD))

    def test_changed_cached_candidate_is_rejected(self):
        original=d.file_sha256
        with patch.object(d,'file_sha256',side_effect=lambda p:'changed' if Path(p)==d.CANDIDATE else original(p)):
            with self.assertRaisesRegex(ValueError,'source changed'):d.candidate()

    def test_existing_destination_is_preserved(self):
        before=(self.dest/'train/preprocessing.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'Destination root exists'):self.create(self.dest)
        self.assertEqual((self.dest/'train/preprocessing.json').read_bytes(),before)

    def test_failed_transform_keeps_incomplete_marker_without_manifest(self):
        path=self.root/'failed'
        with patch.object(writer,'transform',side_effect=ValueError('synthetic geometry block')):
            with self.assertRaisesRegex(ValueError,'geometry block'):self.create(path)
        self.assertTrue((path/'train/INCOMPLETE.txt').exists())
        self.assertFalse((path/'train/preprocessing.json').exists())

    def test_changed_qc_evidence_prevents_publication(self):
        path=self.root/'evidence_changed'
        with patch.object(writer,'qc_evidence',return_value={'changed':True}):
            with self.assertRaisesRegex(ValueError,'before publication'):self.create(path)
        self.assertTrue((path/'train/INCOMPLETE.txt').exists())
        self.assertFalse((path/'train/preprocessing.json').exists())

    def test_two_worker_spawn_on_five_synthetic_pngs(self):
        path=self.root/'workers';self.create(path,workers=2)
        self.assertEqual(self.verify(dest=path)['n_images'],5)

    def test_cli_defaults_to_check_only(self):
        with patch.object(sys,'argv',['preprocess_d_fov_v3']), \
             patch.object(writer,'preflight',return_value=(self.reference,self.fit,self.evidence)), \
             patch.object(writer,'prepare') as prepare,contextlib.redirect_stdout(io.StringIO()):
            writer.main();prepare.assert_not_called()

    def test_cli_does_not_accept_test_split(self):
        with patch.object(sys,'argv',['preprocess_d_fov_v3','--split','test']), \
             contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:writer.main()
        self.assertEqual(error.exception.code,2)


if __name__=='__main__':
    result=unittest.main(verbosity=2,exit=False).result
    print('D V3 PRODUCTION SAFETY CHECKS: '+('PASS' if result.wasSuccessful() else 'FAIL'))
    print('Five temporary synthetic PNG pairs; no FIVES images, run directories, checkpoints or model training.')
    sys.exit(0 if result.wasSuccessful() else 1)
