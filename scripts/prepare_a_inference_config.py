"""Prepare a separate legacy A inference config; do not predict or score anything."""
import argparse
import json
from pathlib import Path
import sys

import torch
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
from utils.output_provenance import KNOWN_A_BEST
from utils.split_manifest import file_sha256, require

SPLIT_HASH = 'ab1e499a5ff932e82aa636985691c71221d1aa63534ca7a5fdbc6a15f6d61444'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/plans/A_raw_seed23_inference.yaml')
    args = parser.parse_args()
    output = args.out.resolve()
    folder = (ROOT / 'artifacts/plans').resolve()
    require(output.is_relative_to(folder) and output != folder and output.suffix == '.yaml',
            'Inference config must be a new YAML under artifacts/plans')
    require(not output.exists(), 'Inference config already exists; refusing overwrite')
    checkpoint = ROOT / 'runs/A_raw/seed23/FIVES/CE_DiceLoss/checkpoint-best.pth'
    require(file_sha256(checkpoint) == KNOWN_A_BEST, 'Original A best checkpoint hash mismatch')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    require(file_sha256(checkpoint) == KNOWN_A_BEST and state['epoch'] == 68, 'Checkpoint changed or epoch differs')
    config = json.loads(json.dumps(state['config']))
    require(config['seed'] == 23 and config['random_seed'] == 55 and config['save_period'] == 70,
            'Unexpected historical A config; stop without editing it')
    manifest = ROOT / 'data/splits/A_raw_seed23_split55'
    require(file_sha256(manifest / 'split.json') == SPLIT_HASH, 'Frozen split metadata changed')
    config.update(split_manifest=str(manifest), split_manifest_sha256=SPLIT_HASH,
                  preprocessing_id='raw', preprocessing_spec={'method': 'raw', 'parameters': {}})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        stream.write('# Derived from the verified legacy best checkpoint; historical config fields preserved.\n')
        stream.write('# No missing resume/code/RNG information has been reconstructed.\n')
        YAML(typ='safe').dump(config, stream)
    print(f'INFERENCE CONFIG PREPARED: {output}', flush=True)
    print('Original A files unchanged. No test data read, prediction, or model performance computed.', flush=True)


if __name__ == '__main__':
    main()
