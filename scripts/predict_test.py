"""Explicit final prediction; never invoked by a training command."""
import argparse
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import ttach as tta
from munch import Munch as Bunch
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'benchmark'
sys.path.insert(0, str(BENCH))
from utils.output_provenance import (output_path, begin_output, prediction_context,
                                     verify_bundle, publish, fresh_sources)
from utils.split_manifest import file_sha256, require


def predict(config_path, checkpoint, out, *, raw_data_root, tta_enabled=False,
            reuse=False, device=None, expected_count=200, model_factory=None):
    out = output_path(out)
    require(reuse or not out.exists(), 'Output already exists; use a new directory or explicit --reuse-verified')
    config_path, checkpoint = Path(config_path).resolve(), Path(checkpoint).resolve()
    before_config, before_checkpoint = file_sha256(config_path), file_sha256(checkpoint)
    with config_path.open(encoding='utf-8') as stream:
        cfg = Bunch(YAML(typ='safe').load(stream))
    require(cfg['dataset']['type'] == 'FIVES', 'This final prediction path supports FIVES only')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    require(file_sha256(checkpoint) == before_checkpoint, 'Checkpoint changed while loading')
    root = Path(cfg['dataset']['path'])
    images = sorted((root / 'test/Original').glob('*.png'))
    masks = sorted((root / 'test/Ground truth').glob('*.png'))
    raw_images = sorted((Path(raw_data_root) / 'test/Original').glob('*.png'))
    raw_masks = sorted((Path(raw_data_root) / 'test/Ground truth').glob('*.png'))
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    context = prediction_context(cfg, state, checkpoint, config_path, images, masks, raw_images, raw_masks,
                                 tta=tta_enabled, device=device, expected_count=expected_count)
    require(context['checkpoint']['sha256'] == before_checkpoint and
            context['config_file_sha256'] == before_config, 'Checkpoint/config changed during preflight')
    if out.exists():
        verify_bundle(out, 'predictions', context)
        print(f'REUSE VERIFIED: {out}', flush=True)
        return out / 'ARTIFACT.json'
    out = begin_output(out)
    from datasets.fives import FIVES
    if model_factory is None:
        import networks as models
        from utils.helpers import get_instance
        model = get_instance(models, 'model', cfg)
    else:
        # Dependency injection for tiny synthetic CPU tests; not exposed by CLI.
        model = model_factory(cfg)
    require(type(model).__name__ == state['arch'], 'Constructed architecture differs from checkpoint')
    model = model.to(device)
    model.load_state_dict(state['state_dict'], strict=True)
    model.eval()
    net = torch.nn.Sequential(model, torch.nn.Sigmoid())
    if tta_enabled:
        transforms = tta.Compose([tta.HorizontalFlip(), tta.VerticalFlip(),
                                 tta.Rotate90(angles=[0, 90]), tta.Scale(scales=[.75, 1, 1.25])])
        net = tta.SegmentationTTAWrapper(net, transforms, merge_mode='mean')
    dataset = FIVES(CFG=cfg, images_path=[str(p) for p in images],
                    mask_paths=[str(p) for p in masks], mode='test')
    with torch.no_grad():
        for i in range(len(dataset)):
            image, _ = dataset[i]
            image = image.unsqueeze(0).to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                probability = net(image)
            probability = probability.float()[0, 0].cpu().numpy()
            require(np.isfinite(probability).all() and probability.shape == (cfg.size, cfg.size),
                    'Invalid probability output')
            encoded_probability = (probability * 255).round().astype(np.uint8)
            ok, encoded = cv2.imencode('.png', encoded_probability)
            require(ok, 'Prediction PNG encoding failed')
            with (out / images[i].name).open('xb') as stream:
                stream.write(encoded.tobytes())
    fresh_sources(context['source_files'])
    manifest = publish(out, 'predictions', context, [p.name for p in images])
    print(f'PREDICTIONS VERIFIED: {len(images)} files; {manifest}', flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-evaluate', action='store_true', required=True,
                        help='Explicit final stage after the experiment protocol is frozen')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--raw-data', type=Path, default=ROOT / 'data/FIVES')
    parser.add_argument('--tta', action='store_true')
    parser.add_argument('--reuse-verified', action='store_true')
    args = parser.parse_args()
    config, checkpoint, out, raw = (p.resolve() for p in (args.config, args.checkpoint, args.out, args.raw_data))
    # Preserve the project's documented benchmark-relative config convention.
    os.chdir(BENCH)
    predict(config, checkpoint, out, raw_data_root=raw, tta_enabled=args.tta, reuse=args.reuse_verified)


if __name__ == '__main__':
    main()
