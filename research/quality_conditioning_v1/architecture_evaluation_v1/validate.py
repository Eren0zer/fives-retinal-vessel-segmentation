"""Synthetic evaluator checks; no real prediction or outcome-based method selection."""
import argparse,json
from pathlib import Path

def run(output):
 import copy,gc,hashlib,subprocess,sys,tempfile,time,unittest
 from unittest.mock import patch
 import cv2,numpy as np,torch
 from research.final_eval_v1.common import read,write,sha,fresh,require,csv_write
 from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
 from research.quality_conditioning_v1.full_v1 import evaluation as main_eval
 from utils import output_provenance as artifacts
 from . import evaluation as e
 from .statistics import analyze_values,CROSS_ARMS,METRICS
 from .contract import ROOT,HERE,PROTOCOL,ARMS,SEEDS,execution_sources,verify_protocol
 class Checks(unittest.TestCase):
  def setUp(self):
   self.temp=tempfile.TemporaryDirectory(prefix='_architecture_eval_check_',dir=ROOT/'artifacts')
   self.root=Path(self.temp.name).resolve();self.addCleanup(self.clean)
  def clean(self):
   gc.collect()
   assert self.root.parent==(ROOT/'artifacts').resolve() and self.root.name.startswith('_architecture_eval_check_')
   self.temp.cleanup()
  def metadata(self):
   return sorted([dict(file=f'{i:02d}_{d}.png',disease=d) for d in ('dr','g','h') for i in range(1,16)],key=lambda r:r['file'])
  def effect(self,r,name='QP-A2'):
   return next(x for x in r['effects'] if x['group']=='all' and x['metric']=='dice' and x['contrast']==name)
  def fixtures(self):
   trace=[dict(epoch=i,draws=480,draw_order_sha256='1'*64,geometry_sha256='2'*64) for i in range(1,71)]
   records=[dict(arm=a,seed=s,traces=trace,best_sha256=hashlib.sha256(f'{a}/{s}'.encode()).hexdigest()) for s in SEEDS for a in ARMS]
   registry=artifacts.begin_output(self.root/'registry')
   write(registry/'REGISTRY.json',dict(records=records,protocol_sha256=sha(PROTOCOL/'PROTOCOL.json')))
   csv_write(registry/'summary.csv',[dict(arm=r['arm'],seed=r['seed']) for r in records])
   (registry/'summary.md').write_text('Synthetic registry fixture.\n')
   artifacts.publish(registry,'aggregate',{'source_files':{}},['REGISTRY.json','summary.csv','summary.md'])
   paths=[]
   for record in records:
    path=artifacts.begin_output(self.root/f"{record['arm']}_{record['seed']}")
    table=[dict(r,**{k:.8+(.01 if record['arm']=='QP' else 0) for k in METRICS}) for r in self.metadata()]
    csv_write(path/'per_image.csv',table)
    context=dict(source_files={},dataset='HRF',arm=record['arm'],model_seed=record['seed'],protocol_sha256=sha(PROTOCOL/'PROTOCOL.json'),
     checkpoint_sha256=record['best_sha256'],registry_path=str(registry),registry_sha256=sha(registry/'ARTIFACT.json'),
     architecture='UnetPlusPlus',architecture_plan_sha256=sha(HERE.parent/'architecture_validation_v1/PLAN.json'))
    context.update(selected_names=[r['file'] for r in table],n_images=len(table))
    write(path/'summary.json',{'synthetic':True})
    (path/'summary.md').write_text('Synthetic evaluation fixture.\n')
    artifacts.publish(path,'evaluation',context,['per_image.csv','summary.json','summary.md']);paths.append(path)
   return paths
  def test_01_signed_null_positive_negative_and_seed_unit(self):
   for difference in (0.,.03,-.02):
    values=np.full((45,3,2,4),.8);values[:,:,1]+=difference
    r=analyze_values(self.metadata(),values,'HRF',n_boot=64)
    self.assertEqual(r['primary'],[]);self.assertEqual(r['sign_flip_replicates'],0)
    self.assertFalse(r['confirmatory_p_values']);self.assertEqual(r['n_images'],45)
    for k in ('estimate','ci_low','ci_high'):self.assertAlmostEqual(self.effect(r)[k],difference)
   values=np.full((45,3,2,4),.8);values[:,:,1]+=np.array([.01,.02,-.03])[None,:,None]
   r=analyze_values(self.metadata(),values,'HRF',n_boot=32)
   self.assertAlmostEqual(self.effect(r)['estimate'],0.)
   np.testing.assert_allclose(self.effect(r)['seed_effects'],[.01,.02,-.03],atol=1e-14)
  def test_02_independent_stratified_bootstrap_10000_and_cross_direction(self):
   rng=np.random.default_rng(9);values=rng.uniform(.6,.8,(45,3,4,4))
   r=analyze_values(self.metadata(),values,'HRF',arm_order=CROSS_ARMS)
   delta=(values[:,:,3,0]-values[:,:,2,0]-values[:,:,1,0]+values[:,:,0,0]).mean(1)
   draws=np.zeros(10000);labels=np.array([x['disease'] for x in self.metadata()]);rng=np.random.default_rng(0)
   for d in sorted(set(labels)):
    cell=delta[labels==d]
    indices=rng.integers(0,len(cell),size=(10000,len(cell)))
    draws+=cell[indices].mean(1)*len(cell)/45
   effect=self.effect(r,'package_effect_difference')
   np.testing.assert_allclose([effect['ci_low'],effect['ci_high']],np.percentile(draws,[2.5,97.5]),atol=1e-14)
   self.assertAlmostEqual(effect['estimate'],delta.mean())
   self.assertEqual(r['primary'],[])
  def test_03_reject_bad_dimensions_membership_nan_and_arm_set(self):
   m=self.metadata();v=np.full((45,3,2,4),.8)
   for a in (v[:,:2],np.full((45,3,2,4),float('nan')),v+.3):
    with self.assertRaises(ValueError):analyze_values(m,a,'HRF',n_boot=8)
   with self.assertRaises(ValueError):analyze_values(m[::-1],v,'HRF',n_boot=8)
   with self.assertRaises(ValueError):analyze_values(m,v,'HRF',n_boot=8,arm_order=('A2','QP','X'))
   with self.assertRaises(ValueError):analyze_values(m,v,'HRF',n_boot=0)
  def test_04_fives_group_counts_quality_gap_and_missing_cells(self):
   m=read(ROOT/'artifacts/final_preparation_v1/PLAN.json')['test_metadata']
   m=sorted([x for x in m if x['file'] not in ('23_A.png','48_A.png')],key=lambda x:x['file'])
   v=np.full((198,3,2,4),.8)
   bad=np.array([int(x['any_bad'])==1 for x in m]);v[bad,:,1]-=.02;v[~bad,:,1]+=.01
   r=analyze_values(m,v,'FIVES198',n_boot=64)
   self.assertEqual(r['status'],'EXPLORATORY');self.assertEqual(r['primary'],[])
   group=next(x for x in r['effects'] if x['group']=='bad_any' and x['metric']=='dice')
   self.assertEqual(group['n_images'],67);self.assertAlmostEqual(group['estimate'],-.02)
   self.assertAlmostEqual(r['quality_gap_reduction'][0]['estimate'],-.03)
   for x in m:
    if x['disease']=='A':x['any_bad']='0'
   # Full200 permits arbitrary synthetic support counts for empty-cell exercise.
   all200=read(ROOT/'artifacts/final_preparation_v1/PLAN.json')['test_metadata']
   for x in all200:
    if x['disease']=='A':x['any_bad']='0'
   r=analyze_values(sorted(all200,key=lambda x:x['file']),np.full((200,3,2,4),.8),'FIVES200',n_boot=16)
   empty=next(x for x in r['effects'] if x['group']=='A|1' and x['metric']=='dice')
   self.assertIsNone(empty['estimate']);self.assertIsNone(empty['ci_low'])
   standard=next(x for x in r['disease_standardized'] if x['quality']==1 and x['metric']=='dice')
   self.assertIn('A|1',standard['missing_cells']);self.assertIsNone(standard['estimate'])
  def test_05_inference_factory_strict_real_architecture_and_offline(self):
   image=torch.rand(1,3,64,64,generator=torch.Generator().manual_seed(3))
   for arm in ARMS:
    torch.manual_seed(23);model=QualityUnetPlusPlus(arm).eval()
    with torch.no_grad():expected=model(image)
    with patch('torch.hub.load_state_dict_from_url',side_effect=AssertionError('Network forbidden')):
     restored=e.inference_model(arm,model.state_dict()).eval()
    with torch.no_grad():self.assertTrue(torch.equal(expected,restored(image)))
    self.assertEqual(restored.architecture,'UnetPlusPlus')
    if arm=='QP':
     with self.assertRaises(RuntimeError):e.inference_model('A2',model.state_dict())
    del model,restored;gc.collect()
  def test_06_FOV_probability_quantization_and_empty_masks(self):
   gt=np.zeros((16,16),bool);gt[2:6,2:6]=True;fov=np.zeros_like(gt);fov[:8,:8]=True
   p=gt.astype(np.uint8)*255;p[10:14,10:14]=255
   r=e.mask_metrics(p,gt,fov);self.assertEqual(r['dice'],1.);self.assertEqual(r['cldice'],1.)
   self.assertLess(r['full_frame_dice'],1.)
   self.assertEqual(e.mask_metrics(np.zeros_like(p),np.zeros_like(gt),fov)['dice'],1.)
   np.testing.assert_array_equal((np.array([.499,.5,.501])*255).round().astype(np.uint8).astype(np.float32)/255>=.5,[False,True,True])
  def test_07_six_bundle_collection_and_tamper_rejection(self):
   paths=self.fixtures();m,v,_=e.collect_evaluations(paths,'HRF')
   self.assertEqual(v.shape,(45,3,2,4));self.assertEqual(m,self.metadata())
   for broken in (paths[:-1],paths[:-1]+[paths[0]]):
    with self.assertRaises(ValueError):e.collect_evaluations(broken,'HRF')
   (paths[0]/'per_image.csv').write_text('corrupt\n')
   with self.assertRaises(ValueError):e.collect_evaluations(paths,'HRF')
  def test_08_cross_analysis_uses_paired_seeds_correct_main_arm_indices(self):
   metadata=self.metadata();old=np.full((45,3,4,4),.8);new=np.full((45,3,2,4),.8)
   old[:,:,3]-=.02;new[:,:,1]-=.01
   with patch.object(e,'collect_evaluations',return_value=(metadata,new,{})), \
        patch.object(main_eval,'collect_evaluations',return_value=(metadata,old,{})), \
        patch.object(e,'destination',side_effect=lambda p:Path(p)):
    target=e.analyze_cross([],[],'HRF',self.root/'cross')
   r=read(target.parent/'report.json');self.assertAlmostEqual(self.effect(r,'package_effect_difference')['estimate'],.01)
   artifacts.verify_bundle(target.parent,'aggregate')
   with patch.object(e,'collect_evaluations',return_value=(metadata[::-1],new,{})), \
        patch.object(main_eval,'collect_evaluations',return_value=(metadata,old,{})):
    with self.assertRaises(ValueError):e.analyze_cross([],[],'HRF',self.root/'invalid_cross')
  def test_09_output_and_CLI_gates(self):
   with self.assertRaises(ValueError):e.destination(ROOT/'artifacts/final_evaluation_v1/overwrite')
   process=subprocess.run([sys.executable,'-B','-m','research.quality_conditioning_v1.architecture_evaluation_v1.evaluation','predict'],cwd=ROOT,capture_output=True,text=True)
   self.assertNotEqual(process.returncode,0)
 output=Path(output).resolve();require(output.parent==HERE and not output.exists(),'New evaluator result path required')
 torch.set_num_threads(2);verify_protocol()
 protected=read(HERE.parent/'architecture_validation_v1/validation_cpu_v1.json')['protected_files'].copy()
 protected.update(read(ROOT/'operations/architecture_training_batch_v1/MANIFEST.json')['pinned_files'])
 protected[str(ROOT/'operations/architecture_training_batch_v1/status.json')]=sha(ROOT/'operations/architecture_training_batch_v1/status.json')
 fresh(protected);started=time.perf_counter()
 result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
 fresh(protected);verify_protocol()
 report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,seconds=time.perf_counter()-started,
  failures=[dict(test=str(t),traceback=x) for t,x in result.failures],errors=[dict(test=str(t),traceback=x) for t,x in result.errors],
  source_files=execution_sources(),protected_files=protected,real_test_prediction=False,CPU_synthetic_only=True,
  limitations=['Full six-checkpoint inference and all real-mask independent audit run after these checks',
  'Cross-architecture effect is secondary descriptive; shared encoder and U-Net family limit scope'])
 write(output,report);print(json.dumps({k:report[k] for k in ('status','tests_run','seconds')}))
 if not result.wasSuccessful():raise SystemExit(1)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('output');args=parser.parse_args();run(args.output)
if __name__=='__main__':main()
