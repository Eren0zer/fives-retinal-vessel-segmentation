"""Synthetic data/checkpoints only. No official FIVES test image is opened."""
import copy,hashlib,itertools,json,shutil,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
import cv2,numpy as np,torch
from ruamel.yaml import YAML
from munch import Munch
from .common import *
from . import statistics as stats,pipeline,d_inputs
from utils import output_provenance as output
from utils.data_provenance import recipe,json_hash
from utils.training_state import canonical_config
sys.path.insert(0,str(ROOT/'tests'))
import test_output_provenance as old

def metadata():
    data=[]
    for d in ('A','D','G','N'):
        for q in (0,1):
            for i in range(2):data.append(dict(file=f'{q}{i}_{d}.png',disease=d,any_bad=str(q),IC=str(1-q),Blur='1',LC='1',score=str(3-q)))
    return sorted(data,key=lambda r:r['file'])
def values_for(data):
    result=np.zeros((len(data),3,7,2))
    for i in range(len(data)):
        for s in range(3):
            base=np.array([.6+i*.001+s*.002,.55+i*.001+s*.002])
            for a,effect in enumerate([0,.02,-.01,0,.01,.015,.025]):result[i,s,a]=base+effect
    return result

class StatisticsChecks(unittest.TestCase):
    def test_holm_fixed_four_and_zero_retained(self):
        np.testing.assert_allclose(stats.holm([.001,.03,.04,.2]),[.004,.09,.09,.2])
        np.testing.assert_allclose(stats.holm([1,1,1,1]),1)
        with self.assertRaises(ValueError):stats.holm([.01,.02,.03])
    def test_sign_flip_against_enumerated_reference(self):
        delta=np.array([1.,2.,3.]);signs=np.array(list(itertools.product([-1,1],repeat=3)))
        exact=(np.abs((signs*delta).mean(1))>=abs(delta.mean())-1e-15).mean()
        self.assertEqual(exact,.25);actual=stats.sign_flip(delta,n=100000)[0];self.assertLess(abs(actual-exact),.01)
        np.testing.assert_array_equal(stats.sign_flip(np.zeros((8,4)),n=100000),np.ones(4))
    def test_sign_flip_is_joint_reproducible_and_direction_symmetric(self):
        x=np.array([[.1,-.1],[.2,-.2],[.3,-.3]])
        a=stats.sign_flip(x,n=4096);np.testing.assert_array_equal(a,stats.sign_flip(x,n=4096));self.assertEqual(a[0],a[1])
    def test_bootstrap_pairs_stay_together_and_cell_counts_fixed(self):
        x=np.array([[0,4],[2,6],[100,104]],float)
        obs,draw,sizes=stats.bootstrap_cells(x,['A','A','D'],n=10000)
        p,sample=stats.combine_cells(obs,draw,sizes)
        np.testing.assert_allclose(p,[34,38]);np.testing.assert_allclose(sample[:,1]-sample[:,0],4)
        np.testing.assert_allclose(draw['D'][:,0],100);self.assertEqual(sizes,{'A':2,'D':1})
    def test_full_prespecified_report_known_effects_and_image_n(self):
        data=metadata();v=values_for(data);report=stats.analyze(data,v,n_boot=256,n_perm=4096)
        self.assertEqual(len(report['primary']),4);self.assertEqual([r['contrast'] for r in report['primary']],['B-A','C-A','D-A','E3-A'])
        self.assertTrue(all(r['n_images']==8 for r in report['primary']));self.assertEqual(report['primary'][2]['p_raw'],1)
        for name,expected in [('S',.01),('U',.015),('I',0),('E3-A',.025)]:
            r=next(r for r in report['effects'] if r['metric']=='dice' and r['group']=='bad_any' and r['contrast']==name)
            self.assertAlmostEqual(r['estimate'],expected);self.assertAlmostEqual(r['ci_low'],expected);self.assertAlmostEqual(r['ci_high'],expected)
        for r in report['quality_gaps']:
            if 'contrast' in r:self.assertAlmostEqual(r['estimate'],0)
    def test_standardization_differs_from_observed_mixture(self):
        obs={'A|1':np.array([0.]),'D|1':np.array([1.]),'G|1':np.array([1.]),'N|1':np.array([1.])};draw={k:np.repeat(v[None,:],100,axis=0) for k,v in obs.items()};sizes={'A|1':7,'D|1':1,'G|1':1,'N|1':1}
        self.assertAlmostEqual(stats.combine_cells(obs,draw,sizes)[0][0],.3);self.assertAlmostEqual(stats.combine_cells(obs,draw,sizes,equal=True)[0][0],.75)
    def test_full200_is_sensitivity_without_extra_p_family(self):
        report=stats.analyze(metadata(),values_for(metadata()),n_boot=32,n_perm=10,confirmatory=False);self.assertEqual(report['primary'],[]);self.assertFalse(report['extra_secondary_p_values'])
    def test_missing_seed_nonfinite_and_missing_arm_rejected(self):
        data=metadata();v=values_for(data)
        for invalid in (v[:,:2],np.where(np.indices(v.shape)[0]==0,np.nan,v)):
            with self.assertRaises(ValueError):stats.analyze(data,invalid,n_boot=8,n_perm=8)
        with self.assertRaises(ValueError):stats.analyze(data,v[:,:,:6],arms=ARMS[:6],n_boot=8,n_perm=8)
    def test_empty_and_single_cells_not_fabricated(self):
        data=[r for r in metadata() if r['disease']!='N'];data=data[:1]+[r for r in data[1:] if r['disease']!='A'];v=values_for(data)
        report=stats.analyze(data,v,n_boot=16,n_perm=32)
        empty=[r for r in report['effects'] if r['group']=='N'];self.assertTrue(empty and all(r['estimate'] is None for r in empty))
        singleton=[r for r in report['effects'] if r['group']=='A'];self.assertTrue(all(r['ci_low'] is None and r['ci_high'] is None for r in singleton))
        self.assertTrue(all(r['estimate'] is None for r in report['disease_standardized'] if r['quality'] in (0,1)))


    def test_seed_effects_reduced_within_images_not_pseudoreplicated(self):
        data=metadata();v=values_for(data);b=ARMS.index('B')
        for seed,effect in enumerate([.06,-.03,0.]):v[:,seed,b,:]=v[:,seed,0,:]+effect
        report=stats.analyze(data,v,n_boot=64,n_perm=512);row=report['primary'][0]
        self.assertAlmostEqual(row['estimate'],.01);np.testing.assert_allclose(row['seed_effects'],[.06,-.03,0],atol=1e-15);self.assertEqual(row['n_images'],8)

class InferenceChecks(unittest.TestCase):
    write_quality=None
    make_checkpoint=old.OutputProvenanceChecks.make_checkpoint
    def write_quality(self):
        data=[]
        for i,p in enumerate(sorted((self.source/'test/Original').glob('*.png'))):data.append(dict(split='test',file=p.name,disease='A',IC=str(1-i),Blur='1',LC='1',score=str(3-i),any_bad=str(i)))
        csv_write(self.root/'quality.csv',data)
    def setUp(self):
        old.OutputProvenanceChecks.setUp(self)
        self.record=dict(arm='A',seed=23,config_file=str(self.config_path),config_sha256=sha(self.config_path),best_checkpoint=str(self.checkpoint),best_sha256=sha(self.checkpoint),config=read(self.root/'runs/A_raw/seed23/run_identity.json')['config'])
        self.binding=dict(protocol_sha256='synthetic-plan',registry_sha256='synthetic-registry',test_names=sorted(p.name for p in (self.source/'test/Original').glob('*.png')),source_files={})
    def rewrite_config(self,cfg):
        run=Path(self.record['config_file']).parent;oldfolder=Path(self.record['best_checkpoint']).parent;newfolder=run/cfg['dataset']['type']/cfg['loss']['type']
        if newfolder!=oldfolder:oldfolder.parent.rename(newfolder.parent)
        folder=newfolder;identity=read(run/'run_identity.json');identity['config']=canonical_config(cfg);identity['config_sha256']=json_hash(identity['config']);(run/'run_identity.json').write_text(json.dumps(identity))
        with (run/'config.yaml').open('w') as f:YAML(typ='safe').dump(identity['config'],f)
        ptr=read(folder/'resume.json');ptr['run_identity_sha256']=sha(run/'run_identity.json')
        for role in ('best','last'):
            p=folder/ptr[role]['file'];state=torch.load(p,map_location='cpu',weights_only=False);state['config']=identity['config'];state['run_identity_sha256']=ptr['run_identity_sha256'];torch.save(state,p);ptr[role]['sha256']=sha(p)
        (folder/'resume.json').write_text(json.dumps(ptr));shutil.copyfile(folder/ptr['best']['file'],folder/'checkpoint-best.pth')
        self.record.update(config=identity['config'],config_file=str(run/'config.yaml'),config_sha256=sha(run/'config.yaml'),best_checkpoint=str(folder/'checkpoint-best.pth'),best_sha256=sha(folder/'checkpoint-best.pth'))
    def predict(self,record=None,target=None,source=None,**kw):
        return pipeline.predict_record(record or self.record,target or self.pred,source or self.source,self.source,binding=self.binding,device='cpu',expected_count=2,model_factory=lambda _:old.DummySeg(),**kw)
    def test_raw_prediction_encoding_and_full_frame_metrics(self):
        self.predict();artifact=output.verify_bundle(self.pred,'predictions');self.assertEqual(artifact['context']['arm'],'A')
        im=cv2.imread(str(self.pred/self.binding['test_names'][0]),cv2.IMREAD_GRAYSCALE);self.assertTrue((im==round(float(torch.sigmoid(torch.tensor(.2)))*255)).all())
        pipeline.evaluate_prediction(self.pred,self.eval,self.source/'test/Ground truth',self.quality,cohort='full',expected_count=2,expected_quality_sha=None)
        artifact=output.verify_bundle(self.eval,'evaluation');self.assertEqual(artifact['context']['selected_names'],self.binding['test_names'])
    def test_E_support_keeps_identity_and_disables_training_augmentation(self):
        cfg=copy.deepcopy(self.record['config']);cfg['dataset']['type']='FIVES_E_factorial_v1';cfg.update(e_arm='E3',e_protocol_sha256=E_SHA,e_runtime_sources={'research/e_factorial_v1/train.py':sha(ROOT/'research/e_factorial_v1/train.py')},quality_aug=True,e_augmentation='photometry_v2_FOV_v3')
        self.rewrite_config(cfg);self.record['arm']='E3'
        with patch('datasets.fives.degrade',side_effect=AssertionError('Training augmentation must not run at test')):self.predict()
        artifact=output.verify_bundle(self.pred,'predictions');self.assertEqual(artifact['context']['effective_config']['dataset']['type'],'FIVES_E_factorial_v1');self.assertEqual(artifact['context']['arm'],'E3')
    def test_B_offline_inputs_bind_to_training_recipe(self):
        old.fixtures.DataProvenanceChecks.create(self)
        cfg=copy.deepcopy(self.record['config']);cfg.pop('dataset_provenance',None);cfg['dataset']['path']=str(self.destination);cfg.update(preprocessing_id='lab_clahe',preprocessing_spec=recipe('lab_clahe'))
        from utils.split_manifest import manifest_indices
        manifest_indices(sorted((self.destination/'train/Original').glob('*.png')),sorted((self.destination/'train/Ground truth').glob('*.png')),cfg)
        self.rewrite_config(cfg);self.record['arm']='B'
        old.fixtures.preprocess.preprocess_dataset(self.source,self.destination,'test',recipe('lab_clahe'),workers=0,expected_count=2)
        self.predict(source=self.destination);self.assertEqual(output.verify_bundle(self.pred,'predictions')['context']['preprocessing']['recipe'],recipe('lab_clahe'))
    def test_C_offline_inputs_bind_to_training_recipe(self):
        old.fixtures.DataProvenanceChecks.create(self,method='green_clahe')
        cfg=copy.deepcopy(self.record['config']);cfg.pop('dataset_provenance',None);cfg['dataset']['path']=str(self.destination);cfg.update(preprocessing_id='green_clahe',preprocessing_spec=recipe('green_clahe'))
        from utils.split_manifest import manifest_indices
        manifest_indices(sorted((self.destination/'train/Original').glob('*.png')),sorted((self.destination/'train/Ground truth').glob('*.png')),cfg)
        self.rewrite_config(cfg);self.record['arm']='C'
        old.fixtures.preprocess.preprocess_dataset(self.source,self.destination,'test',recipe('green_clahe'),workers=0,expected_count=2)
        self.predict(source=self.destination);self.assertEqual(output.verify_bundle(self.pred,'predictions')['context']['preprocessing']['recipe'],recipe('green_clahe'))
    def test_existing_output_tampered_checkpoint_and_wrong_TTA_rejected(self):
        self.predict()
        with self.assertRaises(ValueError):self.predict()
        changed=dict(self.record,arm='E3')
        with self.assertRaises(ValueError):self.predict(record=changed,target=self.root/'artifacts/fresh',tta_enabled=True)
        with self.assertRaises(ValueError):self.predict(record=dict(self.record,best_sha256='bad'),target=self.root/'artifacts/fresh')
    def test_TTA_has_24_unique_transforms_and_constant_prediction_is_preserved(self):
        transforms=list(pipeline.tta_transforms());self.assertEqual(len(transforms),24)
        grid=torch.arange(64,dtype=torch.float32).reshape(1,1,8,8);seen={(tuple(t.augment_image(grid).shape),t.augment_image(grid).numpy().tobytes()) for t in transforms};self.assertEqual(len(seen),24)
        self.predict(tta_enabled=True);ctx=output.verify_bundle(self.pred,'predictions')['context'];self.assertEqual(ctx['arm'],'F');self.assertTrue(ctx['inference']['tta']);self.assertEqual(ctx['source_arm'],'A')
        im=cv2.imread(str(self.pred/self.binding['test_names'][0]),cv2.IMREAD_GRAYSCALE);self.assertTrue((im==140).all())
    def test_missing_official_gate_precedes_all_input_access(self):
        with patch.object(pipeline,'verify_plan',side_effect=AssertionError('No plan/file access before authorization')):
            for stage in ('prepare-inputs','predict','evaluate','analyze'):
                with self.assertRaisesRegex(ValueError,'Explicit separate authorization'):pipeline.main([stage])


    def test_E_validation_and_inference_input_arithmetic_match(self):
        import importlib.util
        spec=importlib.util.spec_from_file_location('_final_fixture_E_data',ROOT/'research/e_factorial_v1/data.py');module=importlib.util.module_from_spec(spec);sys.path.insert(0,str(ROOT/'research/e_factorial_v1'));spec.loader.exec_module(module)
        from datasets.fives import FIVES
        images=sorted((self.source/'test/Original').glob('*.png'));masks=sorted((self.source/'test/Ground truth').glob('*.png'));refs={p.name:dict(image_sha256=sha(p),mask_sha256=sha(m)) for p,m in zip(images,masks)}
        cfg=Munch(self.record['config']);cfg.e_augmentation='photometry_v2_FOV_v3'
        a=module.FactorialDataset(cfg,images,masks,refs,mode='val');b=FIVES(cfg,[str(x) for x in images],[str(x) for x in masks],mode='test')
        for i in range(len(images)):
            x,y=a[i];u,v=b[i];self.assertTrue(torch.equal(x,u));self.assertTrue(torch.equal(y,v))


    def test_equivalent_archived_path_spelling_is_not_a_method_change(self):
        from .lineage import checkpoint_lineage,comparable
        state=torch.load(self.checkpoint,map_location='cpu',weights_only=False);cfg=copy.deepcopy(self.record['config']);cfg['dataset']['path']=str(self.source/'..'/self.source.name)
        self.assertEqual(comparable(cfg),comparable(state['config']))
        lineage,_=checkpoint_lineage(cfg,state,self.checkpoint,sha(self.checkpoint));self.assertFalse(lineage['legacy'])
        cfg['size']+=1
        with self.assertRaisesRegex(ValueError,'configuration differs'):checkpoint_lineage(cfg,state,self.checkpoint,sha(self.checkpoint))
    def test_raw_identity_path_alias_is_hash_checked_without_rewriting(self):
        from .lineage import checkpoint_lineage
        run=self.config_path.parent;identity_path=run/'run_identity.json';identity=read(identity_path);identity['config']['dataset']['path']=str(self.source/'..'/self.source.name);identity['config_sha256']=json_hash(identity['config']);identity_path.write_text(json.dumps(identity));identity_hash=sha(identity_path)
        cp=self.checkpoint.parent;ptr=read(cp/'resume.json');ptr['run_identity_sha256']=identity_hash
        for role in ('best','last'):
            path=cp/ptr[role]['file'];state=torch.load(path,map_location='cpu',weights_only=False);state['run_identity_sha256']=identity_hash;torch.save(state,path);ptr[role]['sha256']=sha(path)
        (cp/'resume.json').write_text(json.dumps(ptr));shutil.copyfile(cp/ptr['best']['file'],self.checkpoint);state=torch.load(self.checkpoint,map_location='cpu',weights_only=False)
        checkpoint_lineage(self.record['config'],state,self.checkpoint,sha(self.checkpoint));self.assertEqual(sha(identity_path),identity_hash)
        identity['config']['size']+=1;identity['config_sha256']=json_hash(identity['config']);identity_path.write_text(json.dumps(identity))
        with self.assertRaisesRegex(ValueError,'identity changed'):checkpoint_lineage(self.record['config'],state,self.checkpoint,sha(self.checkpoint))

class DAdapterChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='final_D_synthetic_');self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name);self.raw=self.root/'raw';self.dest=self.root/'prepared'
        for name in ('Original','Ground truth'):(self.raw/'test'/name).mkdir(parents=True)
        yy,xx=np.ogrid[:256,:256];disk=(xx-127.5)**2+(yy-127.5)**2<=125**2;bgr=np.zeros((256,256,3),np.uint8);bgr[disk]=(25,50,100);gt=np.zeros((256,256),np.uint8);gt[70:160,127:130]=255
        cv2.imwrite(str(self.raw/'test/Original/1_N.png'),bgr);cv2.imwrite(str(self.raw/'test/Ground truth/1_N.png'),gt)
        from utils import d_fov_v3_provenance as d
        self.cfg=dict(preprocessing_spec=d.recipe(),dataset_provenance=dict(transform=d.identity()))
    def inputs(self):
        return sorted((self.dest/'test/Original').glob('*.png')),sorted((self.dest/'test/Ground truth').glob('*.png')),{'1_N.png':dict(file='1_N.png',image_sha256=sha(self.raw/'test/Original/1_N.png'),mask_sha256=sha(self.raw/'test/Ground truth/1_N.png'))}
    def test_fixed_producer_no_GT_decoding_and_source_preservation(self):
        before=sha(self.raw/'test/Ground truth/1_N.png');imread=cv2.imread
        def guarded(path,flags):
            self.assertNotIn('Ground truth',str(path));return imread(path,flags)
        with patch.object(d_inputs.cv2,'imread',side_effect=guarded):d_inputs.prepare_d(self.raw,self.dest,expected_count=1)
        self.assertEqual(sha(self.dest/'test/Ground truth/1_N.png'),before)
        preprocessing,_=d_inputs.verify_d(*self.inputs(),self.cfg);self.assertEqual(preprocessing['recipe'],self.cfg['preprocessing_spec'])
        with self.assertRaises(ValueError):d_inputs.prepare_d(self.raw,self.dest,expected_count=1)
    def test_geometry_failure_leaves_incomplete_and_never_publishes(self):
        cv2.imwrite(str(self.raw/'test/Original/1_N.png'),np.zeros((256,256,3),np.uint8))
        with self.assertRaises(ValueError):d_inputs.prepare_d(self.raw,self.dest,expected_count=1)
        self.assertTrue((self.dest/'test/INCOMPLETE.txt').exists());self.assertFalse((self.dest/'test/preprocessing.json').exists())
    def test_warning_cannot_be_silently_accepted_or_removed(self):
        with patch.object(d_inputs.d,'critical_flags',return_value=['RAW_BOUNDARY_INCONSISTENT']):
            path=d_inputs.prepare_d(self.raw,self.dest,expected_count=1)
            with self.assertRaisesRegex(ValueError,'explicit review'):d_inputs.verify_d(*self.inputs(),self.cfg)
            meta=read(path);release=self.root/'review.json';write(release,dict(preprocessing_manifest_sha256=sha(path),accepted_RGB_warnings=meta['pending_RGB_review'],parameters_changed=False,GT_used=False,model_performance_used=False,user_authorized_acceptance=True))
            d_inputs.verify_d(*self.inputs(),self.cfg,release)
            meta['pending_RGB_review']={};path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'warnings altered'):d_inputs.verify_d(*self.inputs(),self.cfg)

class IntegrationChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='final_report_synthetic_');self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name);self.addCleanup(patch.stopall);patch.object(output,'ROOT',self.root).start();self.base=self.root/'artifacts/final';self.data=metadata();self.values=values_for(self.data);self.registry=dict(metadata=self.data,records=[])
        for j,arm in enumerate(ARMS):
            for s,seed in enumerate(SEEDS):
                record=dict(arm=arm,seed=seed,best_sha256=f'synthetic-{arm}-{seed}');self.registry['records'].append(record);base=self.base/arm/f'seed{seed}'
                pred=output.begin_output(base/'preds')
                for r in self.data:cv2.imwrite(str(pred/r['file']),np.zeros((8,8),np.uint8))
                pctx=dict(n_test=len(self.data),test_files={r['file']:{} for r in self.data},inference={'size':8},source_files={},timing=dict(total_loop_seconds=1,synchronized_inference_seconds=.5,n_images=len(self.data),forward_transforms_per_image=1))
                output.publish(pred,'predictions',pctx,[r['file'] for r in self.data])
                ev=output.begin_output(base/'eval198');table=[dict(**r,dice=float(self.values[i,s,j,0]),cldice=float(self.values[i,s,j,1])) for i,r in enumerate(self.data)];csv_write(ev/'per_image.csv',table);write(ev/'summary.json',{'synthetic':True});(ev/'summary.md').write_text('Synthetic fixture\n')
                ctx=dict(arm=arm,source_arm=arm,model_seed=seed,tta=False,checkpoint_sha256=record['best_sha256'],protocol_sha256='plan',registry_sha256='registry',cohort='deduplicated',selected_names=[r['file'] for r in self.data],threshold=.5,split_manifest_sha256=SPLIT_SHA,n_images=len(self.data),prediction_manifest_sha256=sha(pred/'ARTIFACT.json'),source_files={})
                output.publish(ev,'evaluation',ctx,['per_image.csv','summary.json','summary.md'])
    def test_21_run_synthetic_end_to_end_report(self):
        path=pipeline.aggregate(self.registry,self.base,self.root/'artifacts/report',plan_hash='plan',registry_hash='registry',cohort='deduplicated',n_boot=64,n_perm=256)
        bundle=output.verify_bundle(path.parent,'aggregate');report=read(path.parent/'report.json');self.assertEqual(len(report['primary']),4);self.assertEqual(report['n_images'],16);self.assertEqual(len(report['inference_costs']),21)
    def test_missing_seed_never_silently_averaged(self):
        shutil.rmtree(self.base/'E3/seed7/eval198')
        with self.assertRaises(ValueError):pipeline.load_evaluations(self.registry,self.base,plan_hash='plan',registry_hash='registry',cohort='deduplicated')
    def test_cohort_protocol_or_metadata_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError,'protocol/cohort mismatch'):pipeline.load_evaluations(self.registry,self.base,plan_hash='wrong',registry_hash='registry',cohort='deduplicated')
    def test_tampered_per_image_output_rejected(self):
        p=self.base/'B/seed23/eval198/per_image.csv';p.write_text(p.read_text().replace('0.62','0.92'))
        # Ensure a content change even when the formatting differs.
        with p.open('a') as f:f.write('\n')
        with self.assertRaisesRegex(ValueError,'content changed'):pipeline.load_evaluations(self.registry,self.base,plan_hash='plan',registry_hash='registry',cohort='deduplicated')

    def test_plan_anchor_and_prespecified_fields_reject_changes(self):
        from . import common
        folder=self.root/'plan';folder.mkdir();registry=folder/'REGISTRY.json';write(registry,{'synthetic':True})
        plan=common.plan_body(self.data);plan.update(versions=common.versions(),source_files={},registry_files={str(registry):sha(registry)})
        file=folder/'PLAN.json';write(file,plan);anchor=folder/'FREEZE.json';write(anchor,{'PLAN_sha256':sha(file)})
        common.verify_plan(file);plan['primary']['sign_flip_replicates']=50;file.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError,'Frozen plan changed'):common.verify_plan(file)
        anchor.write_text(json.dumps({'PLAN_sha256':sha(file)}))
        with self.assertRaisesRegex(ValueError,'Prespecified plan field changed'):common.verify_plan(file)

if __name__=='__main__':unittest.main()
