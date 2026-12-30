"""Six-run architecture evaluation with immutable outputs and the frozen input policy."""
import argparse
import importlib.util
from pathlib import Path
import gc
import json
import cv2
import numpy as np
import torch
from research.final_eval_v1.common import read, write, sha, rows, fresh, require, csv_write, digest
from utils import output_provenance as artifacts
from utils.training_state import environment
from .contract import ROOT, HERE, PROTOCOL, RUNS, ARMS, SEEDS, execution_sources, verify_protocol
from research.quality_conditioning_v1.architecture_validation_v1.lineage import completed_run, verify_pairing
from .statistics import analyze_values

OUTPUTS = ROOT / 'artifacts/quality_conditioning_v1/architecture_validation_v1'


def source_binding():
    freeze = read(PROTOCOL / 'FREEZE.json')
    files = dict(freeze['original_source_files'])
    files.update({str(ROOT / relative): value for relative, value in execution_sources().items()})
    files.update({str(path): sha(path) for path in (PROTOCOL / 'PROTOCOL.json', PROTOCOL / 'FREEZE.json')})
    for area in ('prototype_v1', 'integration_v1'):
        files.update({str(path.resolve()): sha(path) for path in (HERE.parent / area).glob('*.py')})
    return files


def destination(path):
    path = Path(path).resolve()
    require(path.is_relative_to(OUTPUTS) and path != OUTPUTS and not path.exists(),
            'New phase2 artifact child directory required')
    return path


def registry(output):
    verify_protocol()
    records = []
    files = source_binding()
    for seed in SEEDS:
        for arm in ARMS:
            record = completed_run(RUNS / arm / f'seed{seed}')
            files.update(record['source_files'])
            records.append(record)
            gc.collect()
    verify_pairing(records)
    target = artifacts.begin_output(destination(output))
    write(target / 'REGISTRY.json', {'records': records, 'protocol_sha256': sha(PROTOCOL / 'PROTOCOL.json')})
    csv_write(target / 'summary.csv', [{k: r[k] for k in
              ('arm', 'seed', 'best_epoch', 'best_validation_F1', 'best_sha256')} for r in records])
    (target / 'summary.md').write_text('All6 full runs and paired traces verified.\n', encoding='utf-8')
    return artifacts.publish(target, 'aggregate', {'source_files': files, 'phase2': True},
                              ['REGISTRY.json', 'summary.csv', 'summary.md'])


def cohort_records(dataset):
    require(dataset in ('HRF', 'FIVES'), 'Choose HRF or FIVES prediction inputs')
    files = {}
    records = []
    if dataset == 'HRF':
        freeze = read(PROTOCOL / 'FREEZE.json')
        fresh(freeze['external_files'])
        manifest = read(PROTOCOL / 'COHORT_MANIFEST.json')
        inputs = read(PROTOCOL / 'INFERENCE_INPUT_AUDIT.json')
        require(inputs['source_manifest_sha256'] == sha(PROTOCOL / 'COHORT_MANIFEST.json'),
                'External input audit differs')
        expected = {r['id']: r for r in inputs['records']}
        for item in manifest['images']:
            records.append(dict(file=item['id'] + '.png', disease=item['disease'],
                image=str(ROOT / item['image']), gt=str(ROOT / item['gt']),
                fov=str(ROOT / item['fov']), input_audit=expected[item['id']]))
            for path_key, hash_key in (('image', 'file_sha256'), ('gt', 'gt_sha256'), ('fov', 'fov_sha256')):
                files[str(ROOT / item[path_key])] = item[hash_key]
        for name in ('COHORT_MANIFEST.json', 'INFERENCE_INPUT_AUDIT.json'):
            files[str(PROTOCOL / name)] = sha(PROTOCOL / name)
    else:
        # Bind to the already completed original raw-input receipt; do not adopt changed GT.
        prior = ROOT / 'artifacts/final_evaluation_v1/A/seed23/preds/ARTIFACT.json'
        old = read(prior)
        require(old['kind'] == 'predictions' and old['status'] == 'complete' and
                old['context_sha256'] == digest(old['context']), 'Original raw-input receipt invalid')
        files[str(prior)] = sha(prior)
        metadata = read(ROOT / 'artifacts/final_preparation_v1/PLAN.json')['test_metadata']
        require(len(metadata) == 200 and {r['file'] for r in metadata} == set(old['context']['test_files']),
                'FIVES cohort differs')
        for item in metadata:
            name = item['file']
            image = ROOT / 'data/FIVES/test/Original' / name
            gt = ROOT / 'data/FIVES/test/Ground truth' / name
            record = old['context']['test_files'][name]
            files[str(image)] = record['raw_image_sha256']
            files[str(gt)] = record['raw_mask_sha256']
            records.append(dict(item, image=str(image), gt=str(gt), fov=None))
    fresh(files)
    return sorted(records, key=lambda r: r['file']), files


def decode_record(record):
    import hashlib
    image = cv2.imread(record['image'], cv2.IMREAD_COLOR)
    gt = cv2.imread(record['gt'], cv2.IMREAD_GRAYSCALE)
    require(image is not None and gt is not None and image.shape[:2] == gt.shape,
            'Unreadable/misaligned input')
    rgb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (512, 512), interpolation=cv2.INTER_NEAREST)
    tensor = np.transpose(rgb / 255., (2, 0, 1)).astype(np.float32)
    g = cv2.resize(gt, (512, 512), interpolation=cv2.INTER_NEAREST) > 127
    f = np.ones_like(g)
    if record['fov']:
        source = cv2.imread(record['fov'], cv2.IMREAD_GRAYSCALE)
        require(source is not None and source.shape == gt.shape, 'Unreadable/misaligned FOV')
        f = cv2.resize(source, (512, 512), interpolation=cv2.INTER_NEAREST) > 127
        hashes = {'nearest512_rgb_sha256': rgb, 'float32_chw_sha256': tensor,
                  'GT512_binary_sha256': g, 'FOV512_binary_sha256': f}
        require(all(hashlib.sha256(array.tobytes()).hexdigest() == record['input_audit'][key]
                    for key, array in hashes.items()), 'External decoded input changed')
    return tensor, g, f


def metric_functions():
    spec = importlib.util.spec_from_file_location('_phase2_metrics', ROOT / 'scripts/eval_quality.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mask_metrics(probability, gt, fov):
    require(probability.dtype == np.uint8 and probability.shape == gt.shape == fov.shape,
            'Invalid stored probability or mask dimensions')
    functions = metric_functions()
    prediction = probability.astype(np.float32) / 255 >= .5
    return dict(dice=float(functions.dice(prediction & fov, gt & fov)),
                cldice=float(functions.cl_dice(prediction & fov, gt & fov)),
                full_frame_dice=float(functions.dice(prediction, gt)),
                full_frame_cldice=float(functions.cl_dice(prediction, gt)))


def write_predictions(model, cohort, device, target):
    device = torch.device(device)
    with torch.no_grad():
        for item in cohort:
            array, _, _ = decode_record(item)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                probability = model(torch.from_numpy(array[None]).to(device)).sigmoid()
            probability = probability.float()[0, 0].cpu().numpy()
            require(probability.shape == (512, 512) and np.isfinite(probability).all()
                    and ((probability >= 0) & (probability <= 1)).all(), 'Invalid model probability')
            success, png = cv2.imencode('.png', (probability * 255).round().astype(np.uint8))
            require(success, 'PNG encoding failed')
            with (target / item['file']).open('xb') as stream:
                stream.write(png.tobytes())


def inference_model(arm, state_dict):
    from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
    model=QualityUnetPlusPlus(arm)
    model.load_state_dict(state_dict,strict=True)
    return model


def predict(registry_path, arm, seed, dataset, output):
    verify_protocol()
    artifacts.verify_bundle(registry_path, 'aggregate')
    require(read(Path(registry_path) / 'REGISTRY.json')['protocol_sha256'] == sha(PROTOCOL / 'PROTOCOL.json'),
            'Registry protocol differs')
    records = read(Path(registry_path) / 'REGISTRY.json')['records']
    verify_pairing(records)
    matched = [r for r in records if (r['arm'], r['seed']) == (arm, seed)]
    require(len(matched) == 1, 'Unknown registered arm/seed')
    record = matched[0]
    current = completed_run(record['run'])
    require(current == record, 'Registered run changed')
    require(torch.cuda.is_available(), 'Fixed evaluation uses CUDA autocast')
    cfg = record['config']
    from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
    state = torch.load(record['best_checkpoint'], map_location='cpu', weights_only=False, mmap=True)
    model = inference_model(arm, state['state_dict'])
    runtime = environment('cuda')
    require(all(state['environment'][key] == runtime[key]
                for key in ('python', 'torch', 'numpy', 'packages')),
            'Training/inference dependencies changed')
    model = model.to('cuda').eval()
    del state
    cohort, files = cohort_records(dataset)
    files.update(source_binding())
    files.update(record['source_files'])
    files[str(Path(registry_path).resolve() / 'ARTIFACT.json')] = sha(Path(registry_path) / 'ARTIFACT.json')
    target = artifacts.begin_output(destination(output))
    write_predictions(model, cohort, 'cuda', target)
    context = dict(source_files=files, dataset=dataset, arm=arm, model_seed=seed,
        architecture='UnetPlusPlus', architecture_plan_sha256=sha(HERE.parent/'architecture_validation_v1/PLAN.json'),
        n_test=len(cohort), test_files={r['file']: r for r in cohort},
        inference={'size': 512, 'threshold': .5, 'tta': False, 'autocast': True},
        protocol_sha256=sha(PROTOCOL / 'PROTOCOL.json'), checkpoint_sha256=record['best_sha256'],
        registry_path=str(Path(registry_path).resolve()), registry_sha256=sha(Path(registry_path) / 'ARTIFACT.json'))
    return artifacts.publish(target, 'predictions', context, [r['file'] for r in cohort])


def evaluate(prediction_path, dataset, output):
    verify_protocol()
    prediction = artifacts.verify_bundle(prediction_path, 'predictions')
    context = prediction['context']
    require(context.get('architecture')=='UnetPlusPlus' and
            context.get('architecture_plan_sha256')==sha(HERE.parent/'architecture_validation_v1/PLAN.json'),
            'Architecture prediction identity differs')
    source_dataset = 'HRF' if dataset == 'HRF' else 'FIVES'
    require(dataset in ('HRF', 'FIVES198', 'FIVES200') and context['dataset'] == source_dataset
            and context['protocol_sha256'] == sha(PROTOCOL / 'PROTOCOL.json'), 'Prediction/protocol cohort differs')
    cohort, files = cohort_records(source_dataset)
    require(context['test_files'] == {r['file']: r for r in cohort}, 'Prediction input identity differs')
    if dataset == 'FIVES198':
        cohort = [r for r in cohort if r['file'] not in ('23_A.png', '48_A.png')]
    result = []
    for item in cohort:
        probability = cv2.imread(str(Path(prediction_path) / item['file']), cv2.IMREAD_UNCHANGED)
        _, gt, fov = decode_record(item)
        metadata = {k: v for k, v in item.items() if k not in ('image', 'gt', 'fov', 'input_audit')}
        result.append(dict(metadata, **mask_metrics(probability, gt, fov)))
    files.update(context['source_files'])
    files[str(Path(prediction_path).resolve() / 'ARTIFACT.json')] = sha(Path(prediction_path) / 'ARTIFACT.json')
    files.update({str(Path(prediction_path).resolve() / name): value['sha256']
                  for name, value in prediction['files'].items()})
    target = artifacts.begin_output(destination(output))
    csv_write(target / 'per_image.csv', result)
    write(target / 'summary.json', {'dataset': dataset, 'n_images': len(result), 'paired_analysis_pending': True})
    (target / 'summary.md').write_text('Image metrics. Paired descriptive inference belongs to the fixed two-arm architecture analysis.\n', encoding='utf-8')
    ctx = dict(source_files=files, dataset=dataset, arm=context['arm'], model_seed=context['model_seed'],
        protocol_sha256=context['protocol_sha256'], checkpoint_sha256=context['checkpoint_sha256'],
        registry_path=context['registry_path'], registry_sha256=context['registry_sha256'],
        selected_names=[r['file'] for r in result], n_images=len(result),
        architecture='UnetPlusPlus', architecture_plan_sha256=context['architecture_plan_sha256'])
    return artifacts.publish(target, 'evaluation', ctx, ['per_image.csv', 'summary.json', 'summary.md'])


def collect_evaluations(paths, dataset):
    require(len(paths) == 6, 'Analysis requires exactly6 evaluation bundles')
    tables, metadata, files = {}, None, source_binding()
    registered = None
    registry_binding = None
    keys = ('file', 'disease') if dataset == 'HRF' else ('file', 'disease', 'IC', 'Blur', 'LC', 'any_bad', 'score')
    from .statistics import METRICS
    for path in paths:
        manifest = artifacts.verify_bundle(path, 'evaluation')
        ctx = manifest['context']
        require(ctx['dataset'] == dataset and ctx['protocol_sha256'] == sha(PROTOCOL / 'PROTOCOL.json'),
                'Evaluation dataset/protocol differs')
        require(ctx.get('architecture')=='UnetPlusPlus' and
                ctx.get('architecture_plan_sha256')==sha(HERE.parent/'architecture_validation_v1/PLAN.json'),
                'Evaluation architecture identity differs')
        binding = (ctx['registry_path'], ctx['registry_sha256'])
        if registry_binding is None:
            require(sha(Path(binding[0]) / 'ARTIFACT.json') == binding[1], 'Registry hash differs')
            artifacts.verify_bundle(binding[0], 'aggregate')
            registry_data = read(Path(binding[0]) / 'REGISTRY.json')
            require(registry_data['protocol_sha256'] == sha(PROTOCOL / 'PROTOCOL.json'), 'Registry protocol differs')
            registered = registry_data['records']
            verify_pairing(registered)
            registry_binding = binding
        require(binding == registry_binding, 'Analysis mixes different training registries')
        identity = (ctx['arm'], ctx['model_seed'])
        selected = [r for r in registered if (r['arm'], r['seed']) == identity]
        require(len(selected) == 1 and selected[0]['best_sha256'] == ctx['checkpoint_sha256'],
                'Evaluation checkpoint differs from its verified registry')
        require(identity not in tables and identity[0] in ARMS and identity[1] in SEEDS,
                'Duplicate or unknown evaluation arm/seed')
        table = rows(Path(path) / 'per_image.csv')
        current = [{key: row[key] for key in keys} for row in table]
        if metadata is None:
            metadata = current
        require(current == metadata, 'Per-image metadata/order differs across evaluations')
        tables[identity] = [[float(r[key]) for key in METRICS] for r in table]
        files.update(ctx['source_files'])
        files[str(Path(path).resolve() / 'ARTIFACT.json')] = sha(Path(path) / 'ARTIFACT.json')
        files[str(Path(path).resolve() / 'per_image.csv')] = sha(Path(path) / 'per_image.csv')
    require(set(tables) == {(a, s) for a in ARMS for s in SEEDS}, 'Missing arm/seed')
    values = np.array([[tables[(a, s)] for a in ARMS] for s in SEEDS]).transpose(2, 0, 1, 3)
    return metadata, values, files


def analyze(paths, dataset, output):
    verify_protocol()
    metadata, values, files = collect_evaluations(paths, dataset)
    report = analyze_values(metadata, values, dataset)
    target = artifacts.begin_output(destination(output))
    write(target / 'report.json', report)
    csv_write(target / 'summary.csv', report['effects'])
    (target / 'summary.md').write_text(
        f"{dataset} paired image analysis. Status {report['status']}.\n"
        'See report.json for conditional CIs, secondary descriptive effects and limitations; no new p-values.\n', encoding='utf-8')
    return artifacts.publish(target, 'aggregate', {'source_files': files, 'dataset': dataset,
        'protocol_sha256': sha(PROTOCOL / 'PROTOCOL.json')}, ['report.json', 'summary.csv', 'summary.md'])


def analyze_cross(paths, main_paths, dataset, output):
    from research.quality_conditioning_v1.full_v1.evaluation import collect_evaluations as collect_main
    from .statistics import CROSS_ARMS
    verify_protocol()
    metadata,values,files=collect_evaluations(paths,dataset)
    old_metadata,old_values,old_files=collect_main(main_paths,dataset)
    require(metadata==old_metadata, 'Cross-architecture images/labels/order differ')
    require(old_values.shape==(len(metadata),3,4,4), 'Main U-Net analysis shape differs')
    combined=np.concatenate([old_values[:,:,[0,3],:],values],axis=2)
    report=analyze_values(metadata,combined,dataset,arm_order=CROSS_ARMS)
    report['cross_architecture_contrast']='(UnetPlusPlus_QP-UnetPlusPlus_A2)-(UNet_QP-UNet_A2)'
    report['cross_architecture_scope']='Secondary descriptive paired package effect difference; common encoder and U-Net family'
    files.update(old_files)
    target=artifacts.begin_output(destination(output))
    write(target/'report.json',report)
    csv_write(target/'summary.csv',report['effects'])
    (target/'summary.md').write_text('Secondary paired cross-architecture package effect; no new p-values.\n',encoding='utf-8')
    return artifacts.publish(target,'aggregate',{'source_files':files,'dataset':dataset,
        'protocol_sha256':sha(PROTOCOL/'PROTOCOL.json'),'cross_architecture':True},
        ['report.json','summary.csv','summary.md'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('registry', 'predict', 'evaluate', 'analyze', 'cross'))
    parser.add_argument('--execute-evaluation', action='store_true', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--registry')
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--dataset', choices=('HRF', 'FIVES', 'FIVES198', 'FIVES200'))
    parser.add_argument('--prediction')
    parser.add_argument('--evaluations', nargs='+')
    parser.add_argument('--main-evaluations', nargs='+')
    args = parser.parse_args()
    if args.stage == 'registry':
        result = registry(args.output)
    elif args.stage == 'predict':
        if not args.registry or not args.arm or args.seed is None or args.dataset not in ('HRF', 'FIVES'):
            parser.error('Prediction requires registry/arm/seed and HRF or FIVES')
        result = predict(args.registry, args.arm, args.seed, args.dataset, args.output)
    elif args.stage == 'evaluate':
        if not args.prediction or args.dataset not in ('HRF', 'FIVES198', 'FIVES200'):
            parser.error('Evaluation requires prediction and an analysis cohort')
        result = evaluate(args.prediction, args.dataset, args.output)
    elif args.stage == 'cross':
        if not args.evaluations or not args.main_evaluations or args.dataset not in ('HRF','FIVES198','FIVES200'):
            parser.error('Cross analysis requires both verified evaluation sets and dataset')
        result=analyze_cross(args.evaluations,args.main_evaluations,args.dataset,args.output)
    else:
        if not args.evaluations or args.dataset not in ('HRF', 'FIVES198', 'FIVES200'):
            parser.error('Analysis requires evaluation paths and an analysis cohort')
        result = analyze(args.evaluations, args.dataset, args.output)
    print(json.dumps({'artifact': str(result)}))


if __name__ == '__main__':
    main()
