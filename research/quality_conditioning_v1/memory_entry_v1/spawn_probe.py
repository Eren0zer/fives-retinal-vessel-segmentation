"""Measure the legacy/minimal Windows worker imports using synthetic samples."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time

# Windows spawn replays this branch in each child, just as it replays a CLI module.
if '--legacy' in sys.argv:
    importlib.import_module('research.quality_conditioning_v1.integration_v1.pilot')
else:
    importlib.import_module('research.quality_conditioning_v1.memory_entry_v1.entry')


class ProbeDataset:
    def __len__(self):
        return 2

    def __getitem__(self, index):
        import os
        import torch
        import research.quality_conditioning_v1.integration_v1.data_adapter
        from research.quality_conditioning_v1.integration_v1.resources import windows_memory_sample
        sample = windows_memory_sample()
        info = torch.utils.data.get_worker_info()
        sample.update(pid=os.getpid(), worker_id=info.id,
                      model_library_loaded='segmentation_models_pytorch' in sys.modules,
                      trainer_loaded='benchmark.trainer' in sys.modules,
                      sklearn_loaded='sklearn' in sys.modules,
                      horizontal=int(torch.rand(()).item() < 0.5),
                      vertical=int(torch.rand(()).item() < 0.5),
                      rotation=int(torch.randint(0, 4, ()).item()))
        return sample


def main():
    import torch
    from torch.utils.data import DataLoader
    parser = argparse.ArgumentParser()
    parser.add_argument('--legacy', action='store_true')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    path = Path(args.output).resolve()
    allowed = Path(__file__).resolve().parent
    if not path.is_relative_to(allowed) or path.exists():
        parser.error('Expected a new probe JSON path in memory_entry_v1')
    started = time.perf_counter()
    loader = DataLoader(ProbeDataset(), batch_size=1, num_workers=2,
                        generator=torch.Generator().manual_seed(25),
                        multiprocessing_context='spawn', persistent_workers=False)
    samples = []
    for batch in loader:
        samples.append({key: value.item() for key, value in batch.items()})
    samples.sort(key=lambda row: row['worker_id'])
    if [row['worker_id'] for row in samples] != [0, 1]:
        raise RuntimeError('Both workers must be observed')
    report = {'mode': 'legacy' if args.legacy else 'minimal',
              'seconds': time.perf_counter()-started,
              'workers': samples, 'sample_kind': 'synthetic metadata only'}
    with path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
