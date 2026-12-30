"""Evaluation-only bindings; never change already trained source manifests."""
from pathlib import Path
from research.final_eval_v1.common import sha
from research.quality_conditioning_v1.full_v1 import contract as main
from research.quality_conditioning_v1.architecture_validation_v1 import contract as architecture
ROOT, HERE = main.ROOT, Path(__file__).resolve().parent
PROTOCOL, RUNS, ARMS, SEEDS = main.PROTOCOL, architecture.RUNS, architecture.ARMS, architecture.SEEDS

def verify_protocol():
    return architecture.verify_design()

def execution_sources():
    files=main.execution_sources()
    files.update(architecture.execution_sources())
    files.update({p.relative_to(ROOT).as_posix():sha(p) for p in sorted(HERE.glob('*.py'))})
    for name in ('PLAN.json','PLAN.md','FREEZE.json','IMPLEMENTATION_READY.json'):
        p=architecture.HERE/name
        files[p.relative_to(ROOT).as_posix()]=sha(p)
    return files
