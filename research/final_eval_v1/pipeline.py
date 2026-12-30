"""Explicit final stages. Default/help/registry preparation never run official inference."""
import argparse,copy,json,time
from pathlib import Path
import cv2,numpy as np,torch,ttach as tta
from munch import Munch
from ruamel.yaml import YAML
from .common import *
from . import statistics
from .d_inputs import prepare_d,verify_d
from .lineage import checkpoint_lineage
from utils import output_provenance as output
from utils.split_manifest import manifest_indices
from utils.data_provenance import verify_transformed
from utils.training_state import environment

def tta_transforms():return tta.Compose([tta.HorizontalFlip(),tta.VerticalFlip(),tta.Rotate90(angles=[0,90]),tta.Scale(scales=[.75,1,1.25])])
def context_for(record,state,config_file,images,masks,raw_images,raw_masks,*,binding,device,tta_enabled,expected_count,d_review=None):
    cfg=Munch(record['config']);checkpoint=Path(record['best_checkpoint'])
    require(record['config_sha256']==sha(config_file) and record['best_sha256']==sha(checkpoint),'Registry config/checkpoint changed')
    lineage,source_files=checkpoint_lineage(cfg,state,checkpoint,record['best_sha256'])
    names=[p.name for p in images]
    require(len(images)==len(masks)==len(raw_images)==len(raw_masks)==expected_count and names==sorted(set(names)),'Incomplete/duplicate test inputs')
    require(all([p.name for p in seq]==names for seq in (masks,raw_images,raw_masks)) and names==binding['test_names'],'Test pairing/frozen membership mismatch')
    data=resolve(cfg.dataset['path']);train_images=sorted((data/'train/Original').glob('*.png'));train_masks=sorted((data/'train/Ground truth').glob('*.png'))
    with benchmark_cwd():manifest_indices(train_images,train_masks,cfg,verify_content=False)
    for name in ('split.json','train.csv','val.csv','dataset_order.csv'):
        p=resolve(cfg.split_manifest)/name;source_files[str(p)]=sha(p)
    files={};references={}
    for name,im,gt,raw_im,raw_gt in zip(names,images,masks,raw_images,raw_masks):
        h=[sha(p) for p in (im,gt,raw_im,raw_gt)];source_files.update({str(p.resolve()):v for p,v in zip((im,gt,raw_im,raw_gt),h)})
        files[name]=dict(zip(('image_sha256','mask_sha256','raw_image_sha256','raw_mask_sha256'),h));references[name]=dict(file=name,image_sha256=h[2],mask_sha256=h[3])
    if cfg['preprocessing_id']=='raw':
        require(cfg['clahe'] is False and cfg['preprocessing_spec']=={'method':'raw','parameters':{}} and all(r['image_sha256']==r['raw_image_sha256'] and r['mask_sha256']==r['raw_mask_sha256'] for r in files.values()),'Raw inputs changed/double transformed')
        preprocessing={'kind':'raw','recipe':cfg['preprocessing_spec']}
    elif cfg['preprocessing_id']=='illum_gamma_fov_v3':
        preprocessing,extra=verify_d(images,masks,references,cfg,d_review);source_files.update(extra)
    else:
        with benchmark_cwd():preprocessing=verify_transformed(images,masks,list(references.values()),cfg,split='test')
        require(preprocessing['recipe']==cfg['dataset_provenance']['recipe'] and preprocessing['transform']==cfg['dataset_provenance']['transform'],'Train/test transform differs')
        p=images[0].parent.parent/'preprocessing.json';source_files[str(p.resolve())]=sha(p)
    runtime=environment(device)
    if not lineage['legacy']:require(all(state['environment'][k]==runtime[k] for k in ('python','torch','numpy','packages')),'Training/inference dependencies changed')
    for relative,h in output.inference_sources().items():source_files[str(ROOT/relative)]=h
    source_files.update(sources());source_files.update(binding['source_files']);source_files[str(config_file.resolve())]=sha(config_file)
    require(cfg['dataset']['type'] in ('FIVES','FIVES_E_factorial_v1'),'Unknown training dataset type')
    if cfg['dataset']['type']=='FIVES_E_factorial_v1':
        require(cfg['e_arm']==record['arm'] and cfg['e_protocol_sha256']==E_SHA,'Wrong E inference identity')
        for relative,h in cfg['e_runtime_sources'].items():require(sha(ROOT/relative)==h,'E source changed before inference')
    return dict(arm='F' if tta_enabled else record['arm'],source_arm=record['arm'],model_seed=record['seed'],protocol_sha256=binding['protocol_sha256'],registry_sha256=binding['registry_sha256'],checkpoint=lineage,effective_config=dict(cfg),config_sha256=digest(dict(cfg)),config_file_sha256=sha(config_file),split_manifest_sha256=cfg['split_manifest_sha256'],preprocessing=preprocessing,n_test=expected_count,test_files=files,inference=dict(size=cfg['size'],threshold=.5,tta=tta_enabled,tta_recipe='D4(8)*scales(.75,1,1.25); inverse then probability mean' if tta_enabled else None,probability_storage='sigmoid; round(prob*255) uint8 PNG',autocast=device.type=='cuda'),runtime=runtime,source_files=source_files)

def predict_record(record,out,input_root,raw_root,*,binding,tta_enabled=False,d_review=None,device='cuda',expected_count=200,model_factory=None):
    require(not tta_enabled or record['arm']=='A','F(A) must use A checkpoints only')
    target=output.output_path(out);require(not target.exists(),'Prediction output exists; no silent reuse')
    config_file=Path(record['config_file']);checkpoint=Path(record['best_checkpoint']);require(sha(checkpoint)==record['best_sha256'],'Checkpoint changed before load')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);require(sha(checkpoint)==record['best_sha256'],'Checkpoint changed while loading')
    images=sorted((Path(input_root)/'test/Original').glob('*.png'));masks=sorted((Path(input_root)/'test/Ground truth').glob('*.png'));raw_images=sorted((Path(raw_root)/'test/Original').glob('*.png'));raw_masks=sorted((Path(raw_root)/'test/Ground truth').glob('*.png'))
    device=torch.device(device);require(device.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable')
    context=context_for(record,state,config_file,images,masks,raw_images,raw_masks,binding=binding,device=device,tta_enabled=tta_enabled,expected_count=expected_count,d_review=d_review)
    require(context['inference']['threshold']==record['config']['threshold']==.5,'Unapproved threshold')
    target=output.begin_output(target)
    if model_factory is None:
        import networks
        from utils.helpers import get_instance
        model=get_instance(networks,'model',record['config'])
    else:model=model_factory(record['config'])
    require(type(model).__name__==state['arch'],'Architecture differs from checkpoint');model.load_state_dict(state['state_dict'],strict=True);model=model.to(device).eval();del state
    net=torch.nn.Sequential(model,torch.nn.Sigmoid())
    if tta_enabled:net=tta.SegmentationTTAWrapper(net,tta_transforms(),merge_mode='mean')
    from datasets.fives import FIVES
    dataset=FIVES(Munch(record['config']),[str(p) for p in images],[str(p) for p in masks],mode='test')
    inference_seconds=0.;start=time.perf_counter()
    with torch.no_grad():
        for i in range(len(dataset)):
            image,_=dataset[i]
            if device.type=='cuda':torch.cuda.synchronize()
            tick=time.perf_counter();image=image.unsqueeze(0).to(device)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):prob=net(image)
            if device.type=='cuda':torch.cuda.synchronize()
            inference_seconds+=time.perf_counter()-tick
            prob=prob.float()[0,0].cpu().numpy();require(prob.shape==(record['config']['size'],record['config']['size']) and np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all(),'Invalid probability')
            ok,png=cv2.imencode('.png',(prob*255).round().astype(np.uint8));require(ok,'Prediction encoding failed')
            with (target/images[i].name).open('xb') as f:f.write(png.tobytes())
    context['timing']=dict(total_loop_seconds=time.perf_counter()-start,synchronized_inference_seconds=inference_seconds,n_images=len(dataset),forward_transforms_per_image=24 if tta_enabled else 1,scope='batch1; includes transfer/forward, excludes decode/PNG; no warmup subtraction')
    fresh(context['source_files']);return output.publish(target,'predictions',context,[p.name for p in images])

def evaluate_prediction(pred,out,raw_gt,quality,*,cohort,exclude=None,expected_count=200,expected_quality_sha=QUALITY_SHA):
    # Reuse only the unchanged Dice/clDice definitions, not the old per-arm bootstrap.
    import importlib.util
    spec=importlib.util.spec_from_file_location('_final_v1_original_metrics',ROOT/'scripts/eval_quality.py');metrics=importlib.util.module_from_spec(spec);spec.loader.exec_module(metrics)
    artifact,metadata,excluded,source_files=output.evaluation_inputs(pred,quality,raw_gt,cohort,exclude,expected_total=expected_count,expected_quality_sha=expected_quality_sha)
    ctx=artifact['context'];validate_metadata(metadata);metadata=sorted(metadata,key=lambda r:r['file']);result=[]
    require(ctx['inference']['threshold']==.5,'Threshold changed')
    for r in metadata:
        probability=cv2.imread(str(Path(pred)/r['file']),cv2.IMREAD_GRAYSCALE);gt=cv2.imread(str(Path(raw_gt)/r['file']),cv2.IMREAD_GRAYSCALE);require(probability is not None and gt is not None,'Unreadable prediction/GT')
        require(probability.shape==(ctx['inference']['size'],ctx['inference']['size']),'Prediction shape differs')
        if gt.shape!=probability.shape:gt=cv2.resize(gt,(probability.shape[1],probability.shape[0]),interpolation=cv2.INTER_NEAREST)
        p=probability.astype(np.float32)/255>=.5;g=gt>127
        result.append({**r,'dice':float(metrics.dice(p,g)),'cldice':float(metrics.cl_dice(p,g))})
    source_files.update(sources());context=dict(arm=ctx['arm'],source_arm=ctx['source_arm'],model_seed=ctx['model_seed'],tta=ctx['inference']['tta'],protocol_sha256=ctx['protocol_sha256'],registry_sha256=ctx['registry_sha256'],prediction_manifest_sha256=sha(Path(pred)/'ARTIFACT.json'),checkpoint_sha256=ctx['checkpoint']['sha256'],config_sha256=ctx['config_sha256'],split_manifest_sha256=ctx['split_manifest_sha256'],cohort=cohort,threshold=.5,n_images=len(result),n_total=expected_count,excluded=excluded,selected_names=[r['file'] for r in result],source_files=source_files)
    target=output.begin_output(out);csv_write(target/'per_image.csv',result);write(target/'summary.json',dict(n_images=len(result),descriptive_means={m:float(np.mean([r[m] for r in result])) for m in ('dice','cldice')},paired_inference='Use final_eval_v1.statistics; this file contains no per-arm significance tests'))
    (target/'summary.md').write_text('Per-image full-frame metrics. Paired inference belongs to the fixed final analysis.\n',encoding='utf-8')
    return output.publish(target,'evaluation',context,['per_image.csv','summary.json','summary.md'])

def load_evaluations(registry,base,*,plan_hash,registry_hash,cohort,include_tta=False):
    arms=ARMS+(('F',) if include_tta else ());metadata=[r for r in registry['metadata'] if cohort=='full' or r['file'] not in EXCLUDE];metadata=sorted(metadata,key=lambda r:r['file']);names=[r['file'] for r in metadata]
    values=np.empty((len(names),3,len(arms),2));source_files={};costs=[]
    for j,arm in enumerate(arms):
        for s,seed in enumerate(SEEDS):
            folder=Path(base)/arm/f'seed{seed}'/('eval200' if cohort=='full' else 'eval198');manifest=output.verify_bundle(folder,'evaluation');ctx=manifest['context'];record=next(r for r in registry['records'] if r['arm']==('A' if arm=='F' else arm) and r['seed']==seed)
            require(ctx['arm']==arm and ctx['source_arm']==record['arm'] and ctx['model_seed']==seed and ctx['tta']==(arm=='F') and ctx['checkpoint_sha256']==record['best_sha256'],'Wrong arm/seed/checkpoint/TTA binding')
            require(ctx['protocol_sha256']==plan_hash and ctx['registry_sha256']==registry_hash and ctx['cohort']==cohort and ctx['selected_names']==names and ctx['threshold']==.5 and ctx['split_manifest_sha256']==SPLIT_SHA,'Evaluation protocol/cohort mismatch')
            data=rows(folder/'per_image.csv');require(len(data)==len(metadata),'Missing image rows')
            for i,(r,m) in enumerate(zip(data,metadata)):
                require(all(str(r[k])==str(v) for k,v in m.items()),'Per-image metadata/order changed')
                values[i,s,j]=[float(r['dice']),float(r['cldice'])]
            source_files.update(ctx['source_files']);source_files[str(folder/'ARTIFACT.json')]=sha(folder/'ARTIFACT.json');source_files[str(folder/'per_image.csv')]=sha(folder/'per_image.csv')
            prediction=output.verify_bundle(Path(base)/arm/f'seed{seed}'/'preds','predictions');require(sha(Path(base)/arm/f'seed{seed}'/'preds/ARTIFACT.json')==ctx['prediction_manifest_sha256'],'Prediction lineage mismatch')
            costs.append(dict(arm=arm,seed=seed,**prediction['context']['timing']))
    return metadata,values,arms,source_files,costs

def aggregate(registry,base,out,*,plan_hash,registry_hash,cohort,include_tta=False,n_boot=10000,n_perm=100000):
    metadata,values,arms,source_files,costs=load_evaluations(registry,base,plan_hash=plan_hash,registry_hash=registry_hash,cohort=cohort,include_tta=include_tta)
    report=statistics.analyze(metadata,values,arms=arms,n_boot=n_boot,n_perm=n_perm,confirmatory=cohort=='deduplicated');report.update(cohort=cohort,inference_costs=costs,official_test=True)
    target=output.begin_output(out);write(target/'report.json',report)
    primary=report['primary']
    if primary:
        csv_write(target/'summary.csv',[{k:r[k] for k in ('contrast','n_images','estimate','ci_low','ci_high','p_raw','p_holm','reject_at_05')} for r in primary])
    else:csv_write(target/'summary.csv',[dict(cohort=cohort,n_images=len(metadata),note='Sensitivity effects and CIs in report.json; no additional confirmatory p-value family')])
    (target/'summary.md').write_text('Fixed paired-image analysis. All four primary comparisons are retained, regardless of direction or significance.\nSee report.json for secondary effects, sparse cells, conditional CIs and inference costs.\n',encoding='utf-8')
    source_files.update(sources());return output.publish(target,'aggregate',dict(protocol_sha256=plan_hash,registry_sha256=registry_hash,cohort=cohort,arms=list(arms),seeds=list(SEEDS),n_boot=n_boot,n_perm=n_perm,source_files=source_files),['summary.csv','summary.md','report.json'])

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['freeze','prepare-inputs','predict','evaluate','analyze']);parser.add_argument('--execute-official-test',action='store_true');parser.add_argument('--arm',choices=ARMS+('F',));parser.add_argument('--seed',type=int,choices=SEEDS);parser.add_argument('--cohort',choices=['deduplicated','full']);parser.add_argument('--include-tta',action='store_true');parser.add_argument('--d-review',type=Path);parser.add_argument('--validation-report',type=Path);args=parser.parse_args(argv)
    if args.stage=='freeze':
        require(not args.execute_official_test and args.validation_report is not None,'Freeze requires passed synthetic report; no execution flag')
        from .registry import freeze
        freeze(args.validation_report);print('PREPARATION FROZEN: 21 selected models; no official-test pixels read.');return
    # Gate precedes plan loading, path enumeration, model construction, or test-pixel reads.
    require(args.execute_official_test,'Explicit separate authorization required: --execute-official-test')
    plan=verify_plan();registry=read(PREPARATION/'REGISTRY.json');plan_hash=sha(PREPARATION/'PLAN.json');reg_hash=sha(PREPARATION/'REGISTRY.json')
    bindings=dict(protocol_sha256=plan_hash,registry_sha256=reg_hash,test_names=[r['file'] for r in registry['metadata']],source_files={**plan['source_files'],**plan['registry_files'],str(PREPARATION/'PLAN.json'):plan_hash})
    if args.stage=='prepare-inputs':
        require(args.arm in ('B','C','D'),'Choose a fixed offline-preprocessing arm')
        record=next(r for r in registry['records'] if r['arm']==args.arm);destination=INPUTS/args.arm
        if args.arm=='D':prepare_d(ROOT/'data/FIVES',destination)
        else:
            import importlib.util
            spec=importlib.util.spec_from_file_location('_final_preprocess',ROOT/'scripts/preprocess.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            module.preprocess_dataset(ROOT/'data/FIVES',destination,'test',record['config']['preprocessing_spec'],workers=0,expected_count=200)
        print('Fixed test preprocessing completed; no inference performed.');return
    if args.stage=='predict':
        require(args.arm is not None and args.seed is not None,'Choose arm and model seed')
        source='A' if args.arm=='F' else args.arm;record=next(r for r in registry['records'] if r['arm']==source and r['seed']==args.seed);input_root=INPUTS/source if source in ('B','C','D') else ROOT/'data/FIVES'
        predict_record(record,OUTPUTS/args.arm/f'seed{args.seed}'/'preds',input_root,ROOT/'data/FIVES',binding=bindings,tta_enabled=args.arm=='F',d_review=args.d_review);return
    require(args.cohort is not None,'Choose the prespecified cohort explicitly')
    if args.stage=='evaluate':
        require(args.arm is not None and args.seed is not None,'Choose arm and seed')
        base=OUTPUTS/args.arm/f'seed{args.seed}';evaluate_prediction(base/'preds',base/('eval198' if args.cohort=='deduplicated' else 'eval200'),ROOT/'data/FIVES/test/Ground truth',ROOT/'data/quality.csv',cohort=args.cohort,exclude=ROOT/'data/test_exclude.txt' if args.cohort=='deduplicated' else None);return
    aggregate(registry,OUTPUTS,OUTPUTS/('analysis198' if args.cohort=='deduplicated' else 'analysis200'),plan_hash=plan_hash,registry_hash=reg_hash,cohort=args.cohort,include_tta=args.include_tta)
if __name__=='__main__':main()
