"""Artificial checkpoints and temporary PNGs only; no original A/FIVES access."""
import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
sys.path.insert(0, str(ROOT / 'scripts'))
import cv2
import numpy as np
import torch
from ruamel.yaml import YAML
import test_data_provenance as fixtures
import predict_test as predictor
import eval_quality as evaluator
import aggregate as aggregator
from utils import output_provenance as output
from utils.split_manifest import manifest_indices, file_sha256
from utils.data_provenance import recipe, json_hash
from utils.training_state import canonical_config, current_sources, environment


class DummySeg(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(.2))

    def forward(self, image):
        return image[:, :1] * 0 + self.bias


class OutputProvenanceChecks(unittest.TestCase):
    def setUp(self):
        # Reuse fixture creation only, not the other TestCase's test methods.
        fixtures.DataProvenanceChecks.setUp(self)
        patch.object(output, 'ROOT', self.root).start()
        self.n_test = 2
        self.quality = self.root / 'quality.csv'
        self.write_quality()
        self.config_path, self.checkpoint = self.make_checkpoint()
        self.pred = self.root / 'artifacts/final/A_raw/seed23/preds'
        self.eval = self.root / 'artifacts/final/A_raw/seed23/eval'

    def write_quality(self):
        names = sorted(p.name for p in (self.source / 'test/Original').glob('*.png'))
        rows = []
        for name in names:
            good = name in {'0000_A.png', '22_A.png', '23_A.png'}
            flag = int(good)
            rows.append({'split': 'test', 'file': name, 'disease': 'N' if good else 'G',
                         'number': int(name.split('_')[0]), 'IC': flag, 'Blur': flag, 'LC': flag,
                         'score': flag * 3, 'any_bad': int(not good)})
        fixtures.write_csv(self.quality, rows)

    def make_checkpoint(self, arm='A_raw', seed=23):
        run = self.root / 'runs' / arm / f'seed{seed}'
        run.mkdir(parents=True, exist_ok=False)
        cfg = copy.deepcopy(self.raw_cfg)
        cfg.update(model={'type': 'DummySeg', 'args': {}}, loss={'type': 'CE_DiceLoss', 'args': {}},
                   dataset={'type': 'FIVES', 'path': str(self.source)},
                   optimizer={'type': 'Adam', 'args': {'lr': .0001, 'weight_decay': .00001}},
                   lr_scheduler={'type': 'CosineAnnealingLR', 'args': {'T_max': 2}},
                   seed=seed, epochs=2, save_dir=str(run), size=8, threshold=.5, amp=False,
                   preprocessing_spec=recipe('raw'))
        manifest_indices(self.images, self.masks, cfg)
        cfg = canonical_config(cfg)
        identity = {'schema_version': 2, 'config': cfg, 'config_sha256': json_hash(cfg),
                    'source_sha256': current_sources(output.SOURCE_ROOT)}
        identity_path = run / 'run_identity.json'
        identity_path.write_text(json.dumps(identity), encoding='utf-8')
        with (run / 'config.yaml').open('w', encoding='utf-8') as stream:
            YAML(typ='safe').dump(cfg, stream)
        folder = run / 'FIVES/CE_DiceLoss'
        journal = folder / 'resume_states'
        journal.mkdir(parents=True)
        best = journal / ('epoch-1-' + 'a' * 32 + '.pth')
        last = journal / ('epoch-2-' + 'b' * 32 + '.pth')
        state = {'schema_version': 2, 'checkpoint_role': 'epoch_boundary', 'arch': 'DummySeg',
                 'state_dict': DummySeg().state_dict(), 'config': cfg, 'epoch': 1,
                 'run_identity_sha256': file_sha256(identity_path), 'environment': environment('cpu')}
        # These are test fixture checkpoints, not claims of historical training.
        torch.save(state, best)
        torch.save(dict(state, epoch=2), last)
        checkpoint = folder / 'checkpoint-best.pth'
        shutil.copyfile(best, checkpoint)
        pointer = {'schema_version': 2, 'run_identity_sha256': file_sha256(identity_path),
                   'best': {'file': best.relative_to(folder).as_posix(), 'sha256': file_sha256(best), 'epoch': 1},
                   'last': {'file': last.relative_to(folder).as_posix(), 'sha256': file_sha256(last), 'epoch': 2}}
        (folder / 'resume.json').write_text(json.dumps(pointer), encoding='utf-8')
        return run / 'config.yaml', checkpoint

    def predict(self, **kwargs):
        options = dict(raw_data_root=self.source, device='cpu', expected_count=self.n_test,
                       model_factory=lambda cfg: DummySeg())
        options.update(kwargs)
        return predictor.predict(self.config_path, self.checkpoint, self.pred, **options)

    def evaluate(self, **kwargs):
        options = dict(cohort='full', expected_total=self.n_test, expected_quality_sha=None, n_boot=8)
        options.update(kwargs)
        return evaluator.evaluate(self.pred, self.eval, self.source / 'test/Ground truth', self.quality, **options)

    def test_prediction_manifest_contains_checkpoint_config_split_and_data(self):
        self.predict()
        artifact = output.verify_bundle(self.pred, 'predictions')
        ctx = artifact['context']
        self.assertEqual(ctx['checkpoint']['sha256'], file_sha256(self.checkpoint))
        self.assertEqual(ctx['split_manifest_sha256'], self.raw_cfg['split_manifest_sha256'])
        self.assertEqual(ctx['preprocessing']['kind'], 'raw')
        self.assertEqual(len(ctx['test_files']), self.n_test)
        self.assertEqual(set(artifact['files']), {p.name for p in (self.source / 'test/Original').glob('*.png')})

    def test_existing_prediction_folder_is_never_overwritten(self):
        self.predict()
        before = {p.name: p.read_bytes() for p in self.pred.iterdir()}
        with self.assertRaisesRegex(ValueError, 'Output already exists'):
            self.predict()
        self.assertEqual({p.name: p.read_bytes() for p in self.pred.iterdir()}, before)

    def test_verified_reuse_does_not_construct_or_run_model(self):
        self.predict()
        factory = Mock(side_effect=AssertionError('Model must not run during verified reuse'))
        self.predict(reuse=True, model_factory=factory)
        factory.assert_not_called()

    def test_count_only_prediction_cache_is_rejected(self):
        self.pred.mkdir(parents=True)
        for name in ('0000_A.png', '0001_A.png'):
            (self.pred / name).write_bytes(b'old PNG sentinel')
        factory = Mock(side_effect=AssertionError('No model may run'))
        with self.assertRaisesRegex(ValueError, 'Missing/incomplete artifact'):
            self.predict(reuse=True, model_factory=factory)
        factory.assert_not_called()

    def test_changed_tta_request_cannot_reuse_plain_predictions(self):
        self.predict()
        with self.assertRaisesRegex(ValueError, 'request mismatch'):
            self.predict(reuse=True, tta_enabled=True)

    def test_changed_checkpoint_rejected_before_evaluation(self):
        self.predict()
        self.checkpoint.write_bytes(b'changed fixture checkpoint')
        with patch.object(evaluator, 'dice', side_effect=AssertionError('No metrics may run')) as metric:
            with self.assertRaisesRegex(ValueError, 'source missing or changed'):
                self.evaluate()
        metric.assert_not_called()

    def test_config_mismatch_rejected_before_model_creation(self):
        with self.config_path.open() as stream:
            cfg = YAML(typ='safe').load(stream)
        cfg['threshold'] = .4
        with self.config_path.open('w') as stream:
            YAML(typ='safe').dump(cfg, stream)
        factory = Mock(side_effect=AssertionError('No model may run'))
        with self.assertRaisesRegex(ValueError, 'config mismatch'):
            self.predict(model_factory=factory)
        factory.assert_not_called()
        self.assertFalse(self.pred.exists())

    def test_unfinished_run_cannot_be_predicted(self):
        pointer = self.checkpoint.parent / 'resume.json'
        value = json.loads(pointer.read_text())
        value['last']['epoch'] = 1
        pointer.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'completed run'):
            self.predict()
        self.assertFalse(self.pred.exists())

    def test_missing_final_payload_cannot_be_predicted(self):
        pointer = json.loads((self.checkpoint.parent / 'resume.json').read_text())
        (self.checkpoint.parent / pointer['last']['file']).unlink()
        with self.assertRaisesRegex(ValueError, 'Resume state missing'):
            self.predict()
        self.assertFalse(self.pred.exists())

    def test_changed_or_missing_prediction_is_rejected(self):
        self.predict()
        p = self.pred / '0000_A.png'
        p.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'output content changed'):
            output.verify_bundle(self.pred, 'predictions')
        p.unlink()
        with self.assertRaisesRegex(ValueError, 'filename set differs'):
            output.verify_bundle(self.pred, 'predictions')

    def test_extra_prediction_or_incomplete_marker_is_rejected(self):
        self.predict()
        extra = self.pred / 'extra.png'
        extra.write_bytes(b'extra')
        with self.assertRaisesRegex(ValueError, 'filename set differs'):
            output.verify_bundle(self.pred, 'predictions')
        extra.unlink()
        (self.pred / output.MARKER).write_text('incomplete')
        with self.assertRaisesRegex(ValueError, 'Missing/incomplete'):
            output.verify_bundle(self.pred, 'predictions')

    def test_tampered_context_hash_is_rejected(self):
        self.predict()
        p = self.pred / output.MANIFEST
        value = json.loads(p.read_text())
        value['context']['n_test'] = 99
        p.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'context hash mismatch'):
            output.verify_bundle(self.pred, 'predictions')

    def test_full_evaluation_identity_and_metrics_remain_valid(self):
        self.predict()
        self.evaluate()
        artifact = output.verify_bundle(self.eval, 'evaluation')
        ctx = artifact['context']
        self.assertEqual(ctx['cohort'], 'full')
        self.assertEqual(ctx['n_images'], self.n_test)
        self.assertEqual(ctx['checkpoint_sha256'], file_sha256(self.checkpoint))
        self.assertEqual(ctx['excluded'], [])
        with (self.eval / 'per_image.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), self.n_test)
        self.assertTrue(all(0 <= float(row['dice']) <= 1 and 0 <= float(row['cldice']) <= 1 for row in rows))

    def test_reuse_evaluation_does_not_compute_metrics(self):
        self.predict()
        self.evaluate()
        with patch.object(evaluator, 'dice', side_effect=AssertionError('No metric recomputation')) as metric:
            self.evaluate(reuse=True)
        metric.assert_not_called()

    def test_threshold_change_rejected_without_computing_metrics(self):
        self.predict()
        with patch.object(evaluator, 'dice', side_effect=AssertionError('No metrics')) as metric:
            with self.assertRaisesRegex(ValueError, 'Threshold differs'):
                self.evaluate(threshold=.4)
        metric.assert_not_called()
        self.assertFalse(self.eval.exists())

    def test_missing_or_wrong_exclusions_are_not_ignored(self):
        self.predict()
        with self.assertRaisesRegex(ValueError, 'exclusion file is missing'):
            self.evaluate(cohort='deduplicated', exclude=self.root / 'missing.txt')
        path = self.root / 'exclude.txt'
        path.write_text('23_A.png\n')
        with self.assertRaisesRegex(ValueError, 'Unexpected duplicate exclusions'):
            self.evaluate(cohort='deduplicated', exclude=path)

    def test_deduplicated_and_full_evaluations_are_separate(self):
        for folder in ('Original', 'Ground truth'):
            for p in (self.source / 'test' / folder).glob('*.png'):
                p.unlink()
            original = (self.source / 'train' / folder / '0000_A.png').read_bytes()
            for name in ('22_A.png', '23_A.png', '32_A.png', '48_A.png'):
                (self.source / 'test' / folder / name).write_bytes(original)
        self.n_test = 4
        self.write_quality()
        self.predict()
        excluded = self.root / 'exclude.txt'
        excluded.write_text('23_A.png\n48_A.png\n')
        self.evaluate(cohort='deduplicated', exclude=excluded)
        artifact = output.verify_bundle(self.eval, 'evaluation')
        self.assertEqual(artifact['context']['selected_names'], ['22_A.png', '32_A.png'])
        with self.assertRaisesRegex(ValueError, 'request mismatch'):
            self.evaluate(reuse=True, cohort='full')

    def test_quality_pin_and_changed_ground_truth_rejected(self):
        self.predict()
        with self.assertRaisesRegex(ValueError, 'Quality table differs'):
            self.evaluate(expected_quality_sha='wrong')
        p = self.source / 'test/Ground truth/0000_A.png'
        p.write_bytes(b'changed GT')
        with self.assertRaisesRegex(ValueError, 'source missing or changed'):
            self.evaluate()

    def test_outputs_cannot_write_into_training_data_or_backup_records(self):
        for path in (self.root / 'runs/A_raw/seed23/preds', self.root / 'data/new', self.root / 'backups/new'):
            with self.assertRaisesRegex(ValueError, 'records are protected'):
                output.begin_output(path)
            self.assertFalse(path.exists())

    def test_both_cli_commands_require_explicit_final_flag(self):
        for module, argv in ((predictor, ['predict_test', '--config', 'x', '--checkpoint', 'y', '--out', 'z']),
                             (evaluator, ['eval_quality', '--pred', 'x', '--out', 'z', '--cohort', 'full'])):
            with patch.object(sys, 'argv', argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    module.main()
            self.assertEqual(error.exception.code, 2)

    def test_known_legacy_config_is_not_modified_or_given_invented_state(self):
        from verify_backup_a import EXPECTED_CONFIG
        original = copy.deepcopy(EXPECTED_CONFIG)
        cfg = copy.deepcopy(original)
        cfg.update(split_manifest=str(self.manifest), split_manifest_sha256=self.raw_cfg['split_manifest_sha256'],
                   preprocessing_id='raw', preprocessing_spec=recipe('raw'))
        state = {'arch': 'Unet', 'epoch': 68, 'config': original, 'state_dict': {'fixture': torch.ones(1)}}
        _, legacy = output.validate_checkpoint_config(cfg, state, output.KNOWN_A_BEST)
        self.assertTrue(legacy)
        self.assertEqual(original, EXPECTED_CONFIG)
        self.assertNotIn('rng', state)
        cfg['random_seed'] = 23
        with self.assertRaisesRegex(ValueError, 'historical config mismatch'):
            output.validate_checkpoint_config(cfg, state, output.KNOWN_A_BEST)
        with self.assertRaisesRegex(ValueError, 'Unknown legacy checkpoint'):
            output.validate_checkpoint_config(cfg, state, 'unknown')

    def test_aggregate_accepts_only_verified_equal_seed_and_cohort_sets(self):
        self.predict()
        self.evaluate()
        data = aggregator.load_runs(self.root / 'artifacts/final', ['A_raw'], set())
        self.assertEqual(set(data['A_raw']), {'seed23'})
        with self.assertRaisesRegex(ValueError, 'cannot drop or restore'):
            aggregator.load_runs(self.root / 'artifacts/final', ['A_raw'], {'23_A.png'})
        target = self.root / 'artifacts/final/A_raw/seed23/eval/per_image.csv'
        target.write_bytes(b'changed rows')
        with self.assertRaisesRegex(ValueError, 'output content changed'):
            aggregator.load_runs(self.root / 'artifacts/final', ['A_raw'], set())

    def test_aggregate_seed_mismatch_is_rejected(self):
        self.predict()
        self.evaluate()
        # Build one verified B/seed42 artifact; A has only seed23.
        self.config_path, self.checkpoint = self.make_checkpoint('B_lab_clahe', 42)
        self.pred = self.root / 'artifacts/final/B_lab_clahe/seed42/preds'
        self.eval = self.root / 'artifacts/final/B_lab_clahe/seed42/eval'
        self.predict()
        self.evaluate()
        with self.assertRaisesRegex(ValueError, 'Seed sets differ'):
            aggregator.load_runs(self.root / 'artifacts/final', ['A_raw', 'B_lab_clahe'], set())

    def test_aggregate_summary_publishes_verified_input_lineage(self):
        self.predict()
        self.evaluate()
        destination = self.root / 'results/aggregate_synthetic'
        argv = ['aggregate', '--final-evaluate', '--runs', str(self.root / 'artifacts/final'),
                '--arms', 'A_raw', '--baseline', 'A_raw', '--n-boot', '8', '--out', str(destination)]
        # Exercise the supported no-plot path without writing global font caches.
        with patch.object(sys, 'argv', argv), patch.dict(sys.modules, {'matplotlib': None}):
            aggregator.main()
        artifact = output.verify_bundle(destination, 'aggregate')
        self.assertEqual(artifact['context']['baseline'], 'A_raw')
        self.assertEqual(set(artifact['files']), {'summary.csv', 'summary.md'})
        self.assertEqual(set(artifact['context']['evaluations']), {'A_raw/seed23'})

    def test_dice_and_cldice_binary_edge_cases_unchanged(self):
        empty = np.zeros((8, 8), dtype=bool)
        line = empty.copy()
        line[4, 1:7] = True
        for p, g, expected in ((empty, empty, 1.), (line, line, 1.), (empty, line, 0.),
                                (line, np.roll(line, 2, axis=0), 0.)):
            self.assertEqual(evaluator.dice(p, g), expected)
            self.assertEqual(evaluator.cl_dice(p, g), expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
