"""Bounded CPU/synthetic checks. Windows worker imports stay lightweight."""
import argparse
import json
from pathlib import Path


def run_checks(output):
    import ast
    import copy
    import gc
    import hashlib
    import os
    import random
    import subprocess
    import sys
    import tempfile
    import time
    import unittest
    from unittest.mock import patch
    import cv2
    import numpy as np
    import torch
    from munch import Munch
    from research.final_eval_v1.common import read, write, sha, fresh, csv_write, verify_plan
    from research.quality_conditioning_v1.integration_v1.validate import (
        IntegrationChecks, TinyQualityModel, ExplodingLoader)
    from research.quality_conditioning_v1.integration_v1.data_adapter import build_loaders
    from research.quality_conditioning_v1.integration_v1.pilot import initialized_model
    from .contract import (ROOT, HERE, PROTOCOL, ARMS, SEEDS, execution_sources,
                           full_configuration, verify_configuration, verify_protocol)
    from .training import FullTrainer, preflight
    from .lineage import inspect_state, verify_pairing
    from .statistics import holm2, quality_diagnostics, analyze_values, METRICS
    from . import evaluation
    from utils import output_provenance as artifacts

    class FixtureQualityModel(TinyQualityModel):
        def forward_with_quality(self, image):
            from research.quality_conditioning_v1.prototype_v1.model import ModelOutput
            features = self.dropout(self.encoder(image))
            quality = None if self.arm == 'A2' else self.quality(features.mean((2, 3)))
            if self.arm in ('QC', 'QP'):
                condition = torch.full_like(quality, .2) if self.arm == 'QC' else quality.detach().sigmoid()
                features = features * (1 + .1 * self.gate(condition).tanh())[:, :, None, None]
            return ModelOutput(self.segmentation(features), quality)

    class FullChecks(IntegrationChecks):
        def config(self, name, workers=0):
            cfg = super().config(name, workers)
            cfg.quality.update(execution_sources=execution_sources(),
                phase2_protocol_sha256=sha(PROTOCOL / 'PROTOCOL.json'),
                phase2_freeze_sha256=sha(PROTOCOL / 'FREEZE.json'))
            return cfg

        def trainer(self, cfg, resume=None, exploding=False, initialization_seed=23):
            random.seed(initialization_seed)
            np.random.seed(initialization_seed)
            torch.manual_seed(initialization_seed)
            model = TinyQualityModel()
            fit, val = build_loaders(cfg, self.dataset(cfg), pin_memory=False)
            if exploding:
                fit = ExplodingLoader(fit)
            return FullTrainer(model, cfg, self.contract, fit, val, 'cpu', resume=resume)

        def artifact_temp(self):
            directory = tempfile.TemporaryDirectory(prefix='_quality_full_check_', dir=ROOT / 'artifacts')
            path = Path(directory.name).resolve()
            self.assertEqual(path.parent, (ROOT / 'artifacts').resolve())
            self.assertTrue(path.name.startswith('_quality_full_check_'))
            self.addCleanup(directory.cleanup)
            return path

        def metadata(self):
            return sorted([dict(file=f'{i:02d}_{d}.png', disease=d)
                           for d in ('dr', 'g', 'h') for i in range(1, 16)], key=lambda r: r['file'])

        def registry_fixture(self, path):
            records = []
            trace = [dict(epoch=i, draws=480, draw_order_sha256='1' * 64, geometry_sha256='2' * 64)
                     for i in range(1, 71)]
            for seed in SEEDS:
                for arm in ARMS:
                    records.append(dict(arm=arm, seed=seed, traces=trace,
                                        best_sha256=hashlib.sha256(f'{arm}/{seed}'.encode()).hexdigest()))
            target = artifacts.begin_output(path)
            write(target / 'REGISTRY.json', dict(records=records, protocol_sha256=sha(PROTOCOL / 'PROTOCOL.json')))
            csv_write(target / 'summary.csv', [dict(arm=r['arm'], seed=r['seed']) for r in records])
            (target / 'summary.md').write_text('Synthetic registry fixture.\n')
            artifacts.publish(target, 'aggregate', {'source_files': {}}, ['REGISTRY.json', 'summary.csv', 'summary.md'])
            return records

        def evaluation_fixtures(self, root):
            registry_path = root / 'registry'
            records = self.registry_fixture(registry_path)
            paths = []
            for record in records:
                path = artifacts.begin_output(root / f"{record['arm']}_{record['seed']}")
                offset = ARMS.index(record['arm']) * .001
                table = [dict(row, **{metric: .8 + offset for metric in METRICS}) for row in self.metadata()]
                csv_write(path / 'per_image.csv', table)
                write(path / 'summary.json', {'synthetic': True})
                (path / 'summary.md').write_text('Synthetic metrics.\n')
                context = dict(source_files={}, dataset='HRF', arm=record['arm'], model_seed=record['seed'],
                    protocol_sha256=sha(PROTOCOL / 'PROTOCOL.json'), checkpoint_sha256=record['best_sha256'],
                    registry_path=str(registry_path), registry_sha256=sha(registry_path / 'ARTIFACT.json'),
                    selected_names=[r['file'] for r in table], n_images=45)
                artifacts.publish(path, 'evaluation', context, ['per_image.csv', 'summary.json', 'summary.md'])
                paths.append(path)
            return paths

        def test_14_all_four_arms_commit_with_matched_traces_and_quality_diagnostics(self):
            traces = []
            for arm in ARMS:
                cfg = self.config('four_' + arm)
                cfg.quality.arm = arm
                cfg.model.type = 'FixtureQualityModel'
                torch.manual_seed(23)
                model = FixtureQualityModel(arm)
                fit, val = build_loaders(cfg, self.dataset(cfg), pin_memory=False)
                FullTrainer(model, cfg, self.contract, fit, val, 'cpu').train()
                state = self.state(cfg)
                counters = inspect_state(state, cfg, planned=4, draws=8)
                self.assertEqual(counters['totals']['attempts'], 12)
                history = state['metrics_history']
                traces.append([(r['draw_order_sha256'], r['geometry_sha256']) for r in history])
                if arm == 'A2':
                    self.assertEqual(history[-1]['train_quality_loss'], 0.)
                    self.assertNotIn('quality_IC_AUROC', history[-1])
                else:
                    self.assertIn('quality_IC_AUROC', history[-1])
                    self.assertIn('quality_IC_AUPRC', history[-1])
                    self.assertGreater(history[-1]['train_quality_loss'], 0)
            self.assertTrue(all(trace == traces[0] for trace in traces))

        def test_15_full_matrix_config_budget_gate_and_tamper_rejection(self):
            destinations = []
            for seed in SEEDS:
                for arm in ARMS:
                    cfg = full_configuration(arm, seed)
                    verify_configuration(cfg)
                    self.assertEqual((cfg['epochs'], cfg['size'], cfg['batch_size'], cfg['num_workers']), (70, 512, 4, 2))
                    self.assertFalse(Path(cfg['save_dir']).exists())
                    destinations.append(cfg['save_dir'])
            self.assertEqual(len(set(destinations)), 12)
            cfg = full_configuration('QP', 23)
            for field, bad_value in (('epochs', 69), ('batch_size', 8), ('seed', 9), ('tta', True)):
                changed = copy.deepcopy(cfg)
                changed[field] = bad_value
                with self.assertRaises((ValueError, KeyError)):
                    verify_configuration(changed)
            cfg['quality']['training_gate'] = 'explicit_training_authorization'
            with self.assertRaises(ValueError):
                verify_configuration(cfg)
            verify_configuration(cfg, authorized=True)

        def test_16_holm2_reference_ties_order_and_invalid_inputs(self):
            np.testing.assert_allclose(holm2([.01, .04]), [.02, .04])
            np.testing.assert_allclose(holm2([.04, .01]), [.04, .02])
            np.testing.assert_allclose(holm2([.03, .03]), [.06, .06])
            np.testing.assert_array_equal(holm2([0, 1]), [0, 1])
            for value in ([.1], [.1, .2, .3], [float('nan'), .1], [-.1, .1], [1.1, .1]):
                with self.assertRaises(ValueError):
                    holm2(value)

        def test_17_FOV_empty_masks_and_probability_roundtrip(self):
            gt = np.zeros((16, 16), dtype=bool)
            gt[2:6, 2:6] = True
            fov = np.zeros_like(gt)
            fov[:8, :8] = True
            p = gt.astype(np.uint8) * 255
            p[10:14, 10:14] = 255
            result = evaluation.mask_metrics(p, gt, fov)
            self.assertEqual(result['dice'], 1.)
            self.assertLess(result['full_frame_dice'], 1.)
            self.assertEqual(result['cldice'], 1.)
            self.assertEqual(evaluation.mask_metrics(np.zeros_like(p), np.zeros_like(gt), fov)['dice'], 1.)
            self.assertEqual(evaluation.mask_metrics(np.zeros_like(p), gt, fov)['cldice'], 0.)
            with self.assertRaises(ValueError):
                evaluation.mask_metrics(p.astype(np.float32), gt, fov)
            probabilities = np.array([.499, .5, .501], dtype=np.float32)
            encoded = (probabilities * 255).round().astype(np.uint8)
            np.testing.assert_array_equal(encoded.astype(np.float32) / 255 >= .5, [False, True, True])

        def test_18_external_statistics_pairing_unit_and_FIVES_exploratory_status(self):
            rng = np.random.default_rng(4)
            values = rng.uniform(.6, .85, (45, 3, 4, 4))
            values[:, :, 3] = values[:, :, 0] + .03
            report = analyze_values(self.metadata(), values, 'HRF', n_boot=64, n_perm=127)
            self.assertEqual(report['n_images'], 45)
            self.assertEqual([r['contrast'] for r in report['primary']], ['QP-A2', 'QP-QC'])
            estimate = next(r for r in report['effects'] if r['group']=='all' and r['metric']=='dice' and r['contrast']=='QP-A2')
            self.assertAlmostEqual(estimate['estimate'], .03)
            self.assertAlmostEqual(estimate['ci_low'], .03)
            zero = analyze_values(self.metadata(), np.full((45,3,4,4), .8), 'HRF', n_boot=32, n_perm=31)
            self.assertEqual([r['raw_p'] for r in zero['primary']], [1., 1.])
            metadata = read(ROOT/'artifacts/final_preparation_v1/PLAN.json')['test_metadata']
            metadata = sorted([r for r in metadata if r['file'] not in ('23_A.png','48_A.png')], key=lambda r:r['file'])
            result = analyze_values(metadata, np.full((198,3,4,4), .8), 'FIVES198', n_boot=24, n_perm=31)
            self.assertEqual(result['status'], 'EXPLORATORY')
            self.assertEqual(result['primary'], [])
            self.assertTrue(result['quality_gap_reduction'])
            with self.assertRaises(ValueError):
                analyze_values(self.metadata(), values[:, :2], 'HRF', n_boot=8, n_perm=7)

        def test_19_quality_rank_metrics_one_class_and_invalid_arrays(self):
            logits = np.array([[-2, -1, 2], [2, 1, 3]], dtype=float)
            target = np.array([[0,0,1], [1,1,1]])
            result = quality_diagnostics(logits, target)
            self.assertEqual(result['quality_IC_AUROC'], 1.)
            self.assertEqual(result['quality_IC_AUPRC'], 1.)
            self.assertEqual(result['quality_LC_AUROC'], '')
            self.assertEqual(result['quality_LC_AUPRC'], '')
            with self.assertRaises(ValueError):
                quality_diagnostics(np.empty((0,3)), np.empty((0,3)))

        def test_20_artifact_collection_analysis_and_incomplete_rejection(self):
            root = self.artifact_temp()
            paths = self.evaluation_fixtures(root)
            metadata, values, _ = evaluation.collect_evaluations(paths, 'HRF')
            self.assertEqual(values.shape, (45,3,4,4))
            self.assertEqual(metadata, self.metadata())
            with patch.object(evaluation, 'destination', side_effect=lambda p: Path(p)):
                output = evaluation.analyze(paths, 'HRF', root / 'analysis')
            artifacts.verify_bundle(output.parent, 'aggregate')
            with self.assertRaises(ValueError):
                evaluation.collect_evaluations(paths[:-1], 'HRF')
            with self.assertRaises(ValueError):
                evaluation.collect_evaluations(paths[:-1] + [paths[0]], 'HRF')
            (paths[0] / 'per_image.csv').write_text('corrupted\n')
            with self.assertRaises(ValueError):
                evaluation.collect_evaluations(paths, 'HRF')

        def test_21_pairing_missing_seed_and_trace_mismatch(self):
            root = self.artifact_temp()
            records = self.registry_fixture(root / 'registry')
            verify_pairing(records)
            with self.assertRaises(ValueError):
                verify_pairing(records[:-1])
            changed = copy.deepcopy(records)
            changed[1]['traces'] = [dict(r) for r in changed[1]['traces']]
            changed[1]['traces'][0]['geometry_sha256'] = '3' * 64
            with self.assertRaises(ValueError):
                verify_pairing(changed)

        def test_22_full_constructor_wiring_and_memory_reserve_guards(self):
            from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
            from . import training
            cfg = Munch.fromDict(full_configuration('QP', 23))
            sample = {'available_ram_bytes':4*1024**3, 'available_commit_bytes':6*1024**3}
            with patch.object(training, 'windows_memory_sample', return_value=sample), \
                 patch('torch.cuda.is_available', return_value=True), \
                 patch('torch.cuda.mem_get_info', return_value=(3*1024**3, 4*1024**3)):
                self.assertEqual(preflight(cfg)['status'], 'PASS')
                sample['available_commit_bytes'] = 1024**3
                advisory = preflight(cfg)
                self.assertEqual(advisory['status'], 'PASS_WITH_MEMORY_ADVISORY')
                self.assertEqual(advisory['reserve_warnings'][0]['resource'], 'available_commit_bytes')
                sample['available_ram_bytes'] = 2 * 1024**3
                self.assertEqual(len(preflight(cfg)['reserve_warnings']), 2)
                with patch('torch.cuda.mem_get_info', return_value=(1024**3, 4*1024**3)):
                    with self.assertRaises(ValueError):
                        preflight(cfg)
                with patch('torch.cuda.is_available', return_value=False):
                    with self.assertRaises(ValueError):
                        preflight(cfg)
            cfg.quality.training_gate = 'explicit_training_authorization'
            model = TinyQualityModel()
            model.initialization_sha256 = cfg.quality.initialization.sha256
            with patch.object(training, 'ResourceProbe'), patch.object(training, 'QualityObjective'), \
                 patch.object(training.Trainer, '__init__', return_value=None) as parent:
                FullTrainer(model, cfg, load_frozen_contract(ROOT), range(120), range(30), 'cuda')
                parent.assert_called_once()
            self.assertFalse(Path(cfg.save_dir).exists())

        def test_23_worker_entry_is_stdlib_only_and_CLI_requires_action(self):
            code = ("import runpy,sys;runpy.run_module('research.quality_conditioning_v1.full_v1.entry',"
                    "run_name='worker_import_probe');assert 'torch' not in sys.modules;"
                    "assert 'segmentation_models_pytorch' not in sys.modules;print('lightweight')")
            process = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, capture_output=True, text=True, check=True)
            self.assertIn('lightweight', process.stdout)
            process = subprocess.run([sys.executable, '-B', '-m', 'research.quality_conditioning_v1.full_v1.entry'],
                                     cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)
            process = subprocess.run([sys.executable, '-B', '-m', 'research.quality_conditioning_v1.full_v1.evaluation',
                                      'predict', '--output', str(ROOT/'artifacts/_must_not_exist')],
                                     cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)
            self.assertFalse((ROOT/'artifacts/_must_not_exist').exists())

        def test_24_all_real_model_arms_share_base_initialization_and_RNG(self):
            digests, rng_states = [], []
            counts = dict(A2=0, QH=16515, QC=21891, QP=21891)
            for arm in ARMS:
                cfg = full_configuration(arm, 23)
                torch.manual_seed(23)
                model = initialized_model(cfg)
                digest = hashlib.sha256()
                for key, value in model.model.state_dict().items():
                    digest.update(key.encode())
                    digest.update(value.detach().cpu().numpy().tobytes())
                digests.append(digest.hexdigest())
                rng_states.append(torch.get_rng_state().clone())
                self.assertEqual(model.added_parameter_count(), counts[arm])
                del model
                gc.collect()
            self.assertEqual(len(set(digests)), 1)
            self.assertTrue(all(torch.equal(rng_states[0], state) for state in rng_states))

        def test_25_decoder_PNG_prediction_and_evaluation_path(self):
            root = self.artifact_temp()
            fov_path = self.root / 'fixture_fov.tif'
            native_fov = np.zeros((32, 32), dtype=np.uint8)
            native_fov[:24, :24] = 255
            self.assertTrue(cv2.imwrite(str(fov_path), native_fov))
            record = dict(file='fixture.png', disease='h', image=str(self.image_dir / self.names[0]),
                          gt=str(self.mask_dir / self.names[0]), fov=None)
            array, gt, _ = evaluation.decode_record(record)
            rgb = cv2.resize(cv2.cvtColor(cv2.imread(record['image']), cv2.COLOR_BGR2RGB),
                             (512, 512), interpolation=cv2.INTER_NEAREST)
            fov = cv2.resize(native_fov, (512, 512), interpolation=cv2.INTER_NEAREST) > 127
            arrays = dict(nearest512_rgb_sha256=rgb, float32_chw_sha256=array,
                          GT512_binary_sha256=gt, FOV512_binary_sha256=fov)
            record.update(fov=str(fov_path), input_audit={key: hashlib.sha256(value.tobytes()).hexdigest()
                                                        for key, value in arrays.items()})
            prediction = artifacts.begin_output(root / 'predictions')
            evaluation.write_predictions(TinyQualityModel().eval(), [record], 'cpu', prediction)
            png = cv2.imread(str(prediction / record['file']), cv2.IMREAD_UNCHANGED)
            self.assertEqual(png.dtype, np.uint8)
            self.assertEqual(png.shape, (512, 512))
            context = dict(source_files={}, dataset='HRF', arm='QP', model_seed=23, n_test=1,
                test_files={record['file']: record}, inference={'size': 512, 'threshold': .5},
                protocol_sha256=sha(PROTOCOL / 'PROTOCOL.json'), checkpoint_sha256='1' * 64,
                registry_path=str(root / 'fixture_registry'), registry_sha256='2' * 64)
            artifacts.publish(prediction, 'predictions', context, [record['file']])
            with patch.object(evaluation, 'cohort_records', return_value=([record], {})), \
                 patch.object(evaluation, 'destination', side_effect=lambda path: Path(path)):
                result = evaluation.evaluate(prediction, 'HRF', root / 'evaluation')
            artifacts.verify_bundle(result.parent, 'evaluation')
            record['input_audit']['float32_chw_sha256'] = '0' * 64
            with self.assertRaises(ValueError):
                evaluation.decode_record(record)

        def test_26_completion_reader_summary_alias_and_CSV_integrity(self):
            from . import lineage
            cfg = self.config('completion_reader')
            self.trainer(cfg).train()
            original_inspect = lineage.inspect_state
            # Substitute the3-epoch fixture budget at the production contract boundary.
            with patch.object(lineage, 'verify_configuration'), \
                 patch.object(lineage, 'inspect_state', side_effect=lambda state, config, **kwargs:
                              original_inspect(state, config, planned=4, draws=8)):
                record = lineage.completed_run(cfg.save_dir, require_summary=False)
                self.assertEqual(record['optimizer_totals']['attempts'], 12)
                with self.assertRaises(FileNotFoundError):
                    lineage.completed_run(cfg.save_dir)
                pointer = json.loads(self.pointer(cfg).read_text())
                write(Path(cfg.save_dir) / 'training_summary.json', dict(status='NORMAL_COMPLETION', normal_exit=0,
                    last_epoch=cfg.epochs, optimizer_step_totals=record['optimizer_totals'],
                    best_epoch=record['best_epoch'], best_validation_F1=record['best_validation_F1'],
                    checkpoint_hashes={key: pointer[key]['sha256'] for key in ('last', 'best')}, elapsed_seconds=1.))
                lineage.completed_run(cfg.save_dir)
                csv_path = Path(cfg.save_dir) / 'val_metrics.csv'
                original_csv = csv_path.read_bytes()
                csv_path.write_bytes(b'\n'.join(original_csv.splitlines()[:-1]) + b'\n')
                with self.assertRaises(ValueError):
                    lineage.completed_run(cfg.save_dir)
                csv_path.write_bytes(original_csv)
                alias = self.pointer(cfg).parent / 'checkpoint-best.pth'
                alias.write_bytes(b'changed alias')
                with self.assertRaises(ValueError):
                    lineage.completed_run(cfg.save_dir)

    output = Path(output).resolve()
    if output.parent != HERE or output.exists():
        raise ValueError('Validation result must be a new full_v1 JSON file')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    verify_protocol()
    frozen = read(PROTOCOL / 'FREEZE.json')
    before = dict(frozen['files'])
    before.update(frozen['original_source_files'])
    for name in ('artifacts/final_evaluation_v1/analysis198/report.json',
                 'artifacts/final_evaluation_v1/analysis200/report.json'):
        before[str(ROOT/name)] = sha(ROOT/name)
    started = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FullChecks)
    with patch('torch.cuda.is_available', return_value=False):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    fresh(before)
    verify_plan()
    report = dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,
        elapsed_seconds=time.perf_counter()-started,failures=[str(t) for t,_ in result.failures],
        errors=[str(t) for t,_ in result.errors],execution_sources=execution_sources(),protected_files=before,
        CPU_only=True,synthetic_pixels_only=True,real_model_initialization_checked=True,
        full_training_run=False,new_model_test_inference_run=False,
        limitations=['New70-epoch CUDA execution not exercised by these CPU checks',
                     'Full constructor CUDA resource wiring mocked; prior two-epoch GPU pilots remain the runtime evidence',
                     'Completion reader test injects a3-epoch synthetic contract and ledger budget',
                     'Synthetic bootstrap/permutation fixtures use reduced repeats except artifact end-to-end fixed defaults'])
    write(output,report)
    print(json.dumps({k:report[k] for k in ('status','tests_run','elapsed_seconds','full_training_run')}))
    if not result.wasSuccessful():
        raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output')
    args=parser.parse_args()
    run_checks(args.output)


if __name__ == '__main__':
    main()
