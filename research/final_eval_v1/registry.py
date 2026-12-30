"""Read completed training records only; never read official-test pixels here."""
import copy,gc,json
from datetime import datetime,timezone
from pathlib import Path
import torch
from ruamel.yaml import YAML
from .common import *
from .lineage import checkpoint_lineage,comparable
from utils.output_provenance import KNOWN_A_BEST,KNOWN_A_FINAL
from utils.training_state import SELECTION,check_history,canonical_config
from utils.split_manifest import manifest_indices
from utils.data_provenance import recipe

def build_registry(destination):
    destination=Path(destination);require(not destination.exists(),'Registry destination exists')
    require(sha(ROOT/'data/quality.csv')==QUALITY_SHA,'Quality metadata changed')
    metadata=[r for r in rows(ROOT/'data/quality.csv') if r['split']=='test'];validate_metadata(metadata)
    require(len(metadata)==200 and {x.strip() for x in (ROOT/'data/test_exclude.txt').read_text().splitlines() if x.strip()}==EXCLUDE,'Wrong test metadata/exclusions')
    require(sum(int(r['any_bad']) for r in metadata if r['file'] not in EXCLUDE)==67,'Primary quality cohort changed')
    records=[];legacy_cfg=None;torch.set_num_threads(1)
    for arm in ARMS:
        for seed in SEEDS:
            run=run_path(arm,seed);summary=read(run/'pilot_summary.json');require(summary['epochs']==70,'Unfinished run')
            is_legacy=(arm,seed)==('A',23)
            kind='FIVES_E_factorial_v1' if arm.startswith('E') else 'FIVES';cp=run/kind/'CE_DiceLoss';best=cp/'checkpoint-best.pth';last=cp/'checkpoint-epoch70.pth'
            best_hash,last_hash=sha(best),sha(last)
            state=torch.load(best,map_location='cpu',weights_only=False)
            if is_legacy:
                require(best_hash==KNOWN_A_BEST and last_hash==KNOWN_A_FINAL,'Protected historical A changed')
                cfg=copy.deepcopy(state['config']);cfg.update(split_manifest=str(ROOT/'data/splits/A_raw_seed23_split55'),split_manifest_sha256=SPLIT_SHA,preprocessing_id='raw',preprocessing_spec={'method':'raw','parameters':{}})
                with benchmark_cwd():cfg=canonical_config(cfg)
                config_file=destination/'legacy_A_seed23_inference.yaml';legacy_cfg=cfg
            else:
                config_file=run/'config.yaml'
                with config_file.open(encoding='utf-8') as f:cfg=YAML(typ='safe').load(f)
                ptr=read(cp/'resume.json');require(ptr['last']['epoch']==70 and ptr['last']['sha256']==last_hash and ptr['best']['sha256']==best_hash,'Commit/alias mismatch')
                require(sha(cp/ptr['last']['file'])==last_hash and sha(cp/ptr['best']['file'])==best_hash,'Journal payload mismatch')
                identity=read(run/'run_identity.json');require(sha(run/'run_identity.json')==ptr['run_identity_sha256']==state['run_identity_sha256'] and identity['checkpoint_selection']==SELECTION,'Run identity mismatch')
                require(comparable(identity['config'])==comparable(cfg),'Config/identity differs beyond equivalent paths')
                check_history(state,cfg)
            require(cfg['seed']==seed and cfg['random_seed']==55 and cfg['epochs']==70 and cfg['size']==512 and cfg['batch_size']==4 and cfg['num_workers']==2 and cfg['clahe'] is False and cfg['tta'] is False,'Common method/seed mismatch')
            require(cfg['model']=={'type':'Unet','args':{}} and cfg['loss']=={'type':'CE_DiceLoss','args':{}} and cfg['optimizer']=={'type':'Adam','args':{'lr':.0001,'weight_decay':.00001}} and cfg['lr_scheduler']=={'type':'CosineAnnealingLR','args':{'T_max':70}},'Architecture/loss/budget changed')
            require(cfg['split_manifest_sha256']==SPLIT_SHA and resolve(cfg['save_dir'])==run.resolve() and cfg['threshold']==.5,'Frozen split/output/threshold changed')
            expected_method={'A':'raw','B':'lab_clahe','C':'green_clahe','D':'illum_gamma_fov_v3','E1':'raw','E2':'raw','E3':'raw'}[arm]
            require(cfg['preprocessing_id']==expected_method and cfg['preprocessing_spec']==recipe(expected_method),'Wrong arm/preprocessing recipe')
            data_root=resolve(cfg['dataset']['path'])
            with benchmark_cwd():fit,val=manifest_indices(sorted((data_root/'train/Original').glob('*.png')),sorted((data_root/'train/Ground truth').glob('*.png')),cfg,verify_content=False)
            require(len(fit)==480 and len(val)==120,'Training partition membership changed')
            if arm.startswith('E'):
                require(cfg['e_arm']==arm and cfg['e_protocol_sha256']==E_SHA and sha(cfg['e_protocol_file'])==E_SHA and cfg['e_training_gate']=='explicit_training_authorization','E method/gate mismatch')
                require(cfg['e_sampling']==('legacy_subset_without_replacement' if arm=='E2' else 'disease_normalized_quality3_replacement') and cfg['e_augmentation']==('none' if arm=='E1' else 'photometry_v2_FOV_v3'),'E intervention mismatch')
                for relative,h in cfg['e_runtime_sources'].items():require(sha(ROOT/relative)==h,'E source changed')
            metrics=rows(run/'val_metrics.csv');require([int(r['epoch']) for r in metrics]==list(range(1,71)),'Metrics incomplete')
            selected=max(metrics,key=lambda r:float(r['F1']));require(state['epoch']==int(selected['epoch']),'Strict legacy selection mismatch')
            for tensor in state['state_dict'].values():
                if torch.is_tensor(tensor) and tensor.is_floating_point():require(torch.isfinite(tensor).all().item(),'Nonfinite selected model')
            with benchmark_cwd():lineage,lineage_files=checkpoint_lineage(cfg,state,best,best_hash)
            record=dict(arm=arm,seed=seed,run=str(run),config_file=str(config_file),config_sha256=None if is_legacy else sha(config_file),best_checkpoint=str(best),best_sha256=best_hash,final_checkpoint=str(last),final_sha256=last_hash,best_epoch=state['epoch'],best_validation_F1=float(selected['F1']),legacy=is_legacy,training_counters_available=not is_legacy,lineage_files=lineage_files,dataset_root=str(resolve(cfg['dataset']['path'])),preprocessing_id=cfg['preprocessing_id'],split_manifest_sha256=SPLIT_SHA,config=cfg)
            records.append(record);del state;gc.collect()
    destination.mkdir(parents=True,exist_ok=False);(destination/'INCOMPLETE.txt').write_text('Preparation not yet frozen. No official-test execution.\n')
    with (destination/'legacy_A_seed23_inference.yaml').open('x',encoding='utf-8') as f:YAML().dump(legacy_cfg,f)
    records[0]['config_sha256']=sha(records[0]['config_file'])
    data=dict(version='final_eval_v1',records=records,seeds=list(SEEDS),arms=list(ARMS),excluded_attempts=[str(ROOT/'runs/D_illum_gamma_fov_v3/seed7'),str(ROOT/'runs/E3_quality_photo_fov_v3_v1/seed7')],metadata=sorted([{k:r[k] for k in ('file','disease','IC','Blur','LC','score','any_bad')} for r in metadata],key=lambda r:r['file']),official_test_pixels_read=False)
    write(destination/'REGISTRY.json',data);return data

def freeze(validation_report,destination=PREPARATION):
    report=read(validation_report);require(report['status']=='PASS' and report['tests_run']>0,'Synthetic validation missing/failed');fresh(report['source_files'])
    data=build_registry(destination)
    pinned={str(Path(destination)/name):sha(Path(destination)/name) for name in ('REGISTRY.json','legacy_A_seed23_inference.yaml')}
    pinned[str(ROOT/'data/quality.csv')]=QUALITY_SHA;pinned[str(ROOT/'data/test_exclude.txt')]=sha(ROOT/'data/test_exclude.txt')
    plan=plan_body(data['metadata']);plan.update(created_utc=datetime.now(timezone.utc).isoformat(),versions=versions(),source_files=sources(),registry_files=pinned,validation_report=str(Path(validation_report).resolve()),validation_report_sha256=sha(validation_report),test_input_status={a:'Not yet produced; explicit official preprocessing authorization required' for a in ('B','C','D')})
    write(Path(destination)/'PLAN.json',plan);write(Path(destination)/'FREEZE.json',dict(PLAN_sha256=sha(Path(destination)/'PLAN.json'),REGISTRY_sha256=sha(Path(destination)/'REGISTRY.json'),official_test_authorized=False));(Path(destination)/'INCOMPLETE.txt').unlink();return plan
