"""Prepared-matrix and no-long-run-without-notice guards; no training or inference."""
from pathlib import Path
import json,copy
from research.normalization_selection_v1.common import ROOT,HERE,ART,read,sha,verify_cfg
from research.normalization_selection_v1.training import execute
from research.normalization_selection_v1.state import atomic_json

def main():
    matrix=read(HERE/'prepared/MATRIX.json');full=[r for r in matrix['records'] if r['kind']=='full'];checks=[]
    for rec in full:
        if Path(rec['run']).exists():raise ValueError('Unexpected full training destination')
    try:execute(full[0]['config'])
    except ValueError as e:
        if 'notice' not in str(e):raise
        checks.append('full_without_notice_refused_before_model_construction')
    else:raise AssertionError('Full training accepted without notice')
    cfg=read(next(r['config'] for r in full if r['arm']=='imagenet'));bad=copy.deepcopy(cfg);bad['study']['normalization']['std'][0]=1.
    try:verify_cfg(bad)
    except ValueError:checks.append('changed_normalization_parameters_refused')
    else:raise AssertionError('Changed normalization accepted')
    for p,expected in read(HERE/'FORK_PROVENANCE.json')['protected_originals'].items():
        if sha(ROOT/p)!=expected:raise AssertionError('Protected source modified')
    checks.append('original_source_hashes_unchanged')
    if any(Path(rec['run']).exists() for rec in full):raise AssertionError('Guard created a full run')
    atomic_json(ART/'PREPARED_GUARDS.json',dict(status='PASS',checks=checks,full_training_started=False))
    print(json.dumps(dict(status='PASS',checks=checks)))
if __name__=='__main__':main()
