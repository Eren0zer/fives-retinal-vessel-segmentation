"""Preserve historical bytes; compare only declared filesystem fields by normalized path."""
import copy
from pathlib import Path
from .common import *
from utils import output_provenance as original
from utils.training_state import reference_path

def comparable(cfg):
    result=copy.deepcopy(dict(cfg))
    for key in ('save_dir','split_manifest','quality_csv'):
        if result.get(key):result[key]=os.path.normcase(str(resolve(result[key])))
    if result.get('dataset',{}).get('path'):result['dataset']['path']=os.path.normcase(str(resolve(result['dataset']['path'])))
    return result

def checkpoint_lineage(cfg,state,checkpoint,checkpoint_sha):
    if state.get('schema_version')!=2:
        with benchmark_cwd():return original.checkpoint_lineage(cfg,state,checkpoint,checkpoint_sha)
    require(state.get('checkpoint_role')=='epoch_boundary' and state.get('arch')==cfg['model']['type'] and bool(state.get('state_dict')),'Incomplete/wrong checkpoint architecture')
    require(comparable(cfg)==comparable(state['config']),'Checkpoint configuration differs beyond equivalent filesystem paths')
    run=resolve(state['config']['save_dir']);identity_path=run/'run_identity.json';identity=read(identity_path)
    require(sha(identity_path)==state['run_identity_sha256'] and identity['config_sha256']==digest(identity['config']),'Training identity changed')
    require(comparable(identity['config'])==comparable(state['config']),'Training identity/checkpoint config differs')
    for name,h in original.inference_sources().items():require(identity['source_sha256'].get(name)==h,'Training/inference source changed: '+name)
    pointer_path=run/cfg['dataset']['type']/cfg['loss']['type']/'resume.json';pointer=read(pointer_path)
    require(pointer['schema_version']==2 and pointer['run_identity_sha256']==state['run_identity_sha256'] and pointer['last']['epoch']==cfg['epochs'] and pointer['best']['sha256']==checkpoint_sha and pointer['best']['epoch']==state['epoch'],'Requires completed run and its strict validation-selected best')
    best=reference_path(pointer_path.parent,pointer['best']);last=reference_path(pointer_path.parent,pointer['last'])
    require(sha(best)==checkpoint_sha==sha(checkpoint) and sha(last)==pointer['last']['sha256'],'Committed checkpoint content changed')
    return dict(path=str(Path(checkpoint).resolve()),sha256=checkpoint_sha,epoch=state['epoch'],arch=state['arch'],historical_config=state['config'],checkpoint_recorded_config=state['config'],legacy=False,historical_code_hashes_available=True,run_identity_sha256=state['run_identity_sha256'],path_comparison='Only save_dir/split_manifest/quality_csv/dataset.path use normalized filesystem equivalence; stored bytes remain untouched'),{str(Path(checkpoint).resolve()):checkpoint_sha,str(identity_path):sha(identity_path),str(pointer_path):sha(pointer_path),str(last):pointer['last']['sha256']}
