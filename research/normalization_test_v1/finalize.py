"""Publish only after independent test/HRF verification; no training or model selection."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib,math
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/normalization_test_v1_2026-12-04'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def write(p,d):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
 audit=read(OUT/'INDEPENDENT_VERIFICATION.json');assert audit['status']=='PASS' and audit['independent_prediction_rows']==1470
 check=read(OUT/'VERIFICATION.json');assert check['status']=='PASS'
 results={ds:read(OUT/ds/'RESULTS.json') for ds in ('FIVES198','FIVES200','HRF')}
 val=read(ROOT/'artifacts/normalization_selection_v1_2026-12-03/validation_comparison/RESULTS.json');records=read(OUT/'REGISTRY.json')
 def valmean(arm,group):return next(x['mean'] for x in val['summaries'] if (x['arm'],x['group'],x['metric'])==(arm,group,'dice'))
 def mean(ds,arm,group,metric):return next(x['mean'] for x in results[ds]['descriptive'] if (x['arm'],x['group'],x['metric'])==(arm,group,metric))
 def effect(ds,group,metric):return next(x for x in results[ds]['effects'] if (x['group'],x['metric'])==(group,metric))
 def pp(x):return f"{100*x['estimate']:+.4f} [{100*x['ci_low']:+.4f}, {100*x['ci_high']:+.4f}]"
 summary=[]
 for arm in ('raw','imagenet'):
  summary.append(dict(arm=arm,VAL_all_Dice=valmean(arm,'all'),VAL_bad_Dice=valmean(arm,'bad'),FIVES198_all_Dice=mean('FIVES198',arm,'all','dice'),FIVES198_bad_Dice=mean('FIVES198',arm,'bad','dice'),FIVES198_good_Dice=mean('FIVES198',arm,'good','dice'),FIVES200_all_Dice=mean('FIVES200',arm,'all','dice'),HRF_FOV_Dice=mean('HRF',arm,'all','dice')))
 key=[]
 for ds,group in [('FIVES198','all'),('FIVES198','bad'),('FIVES198','good'),('FIVES200','all'),('HRF','all')]:
  for metric in ('dice','precision','recall','cldice','thin_skeleton_recall','long_missed_fraction_ge8'):
   row=effect(ds,group,metric);key.append(dict(dataset=ds,**row))
 now=datetime.now(timezone.utc);start=datetime.fromisoformat(read(OUT/'PLAN.json')['started_utc']);elapsed=(now-start).total_seconds()
 result=dict(status='COMPLETE_VERIFIED_TEST_AND_HRF',completed_utc=now.isoformat(),elapsed_seconds=elapsed,summary=summary,key_effects=key,models=records,
  primary='FIVES198/bad per-image Dice,imagenet minus raw',new_training_runs=0,optimizer_steps=0,new_model_image_forwards=1470,baseline_replay_forwards=2,TTA=False,
  interpretation='Exploratory fixed-checkpoint extension of a validation-known comparison. Test/HRF were used previously in development; not a fresh confirmatory holdout. Conditional pointwise CIs do not establish equivalence or cover patient/future-seed/multiplicity uncertainty.',
  old_training_runs_preserved=True,total_completed_full_training_inventory=77)
 write(OUT/'SUMMARY.json',result)
 lines=['NORMALIZASYON KARSILASTIRMASI - FIVES TEST VE HRF','', 'Tamamlanma (Türkiye): '+now.astimezone(timezone(timedelta(hours=3))).isoformat(),'',
  'Kapsam: iki kol x üç seed; validation macro Dice ile daha önce seçilmiş altı sabit model. Yeni eğitim, optimizer adımı, eşik araması veya TTA yok.',
  'FIVES198 ana analiz (düşük67,iyi131),FIVES200 duyarlılık analizi;HRF45 sağlanan FOV ile dış değerlendirme. Önceden belirlenmiş23_A.png/48_A.png dışlamaları aynı kaldı.','',
  'GÖRÜNTÜ BAŞINA DICE (%)','Kol | VAL120 | VAL düşük28 | FIVES198 | FIVES düşük67 | FIVES iyi131 | FIVES200 | HRF FOV']
 for row in summary:lines.append(row['arm']+' | '+' | '.join(f'{100*v:.4f}' for k,v in row.items() if k!='arm'))
 lines+=['','NORMALIZASYON EKSİ KONTROL (yüzde puan;koşullu %95 aralık)']
 for row in key:lines.append(f"{row['dataset']}/{row['group']} {row['metric']}: {pp(row)};seed farkları: "+', '.join(f'{100*x:+.4f}' for x in row['seed_effects']))
 lines+=['','YORUM SINIRLARI',
  'FIVES test ve HRF önceki geliştirme adımlarında görüldü. Sonuçlar keşifseldir;bağımsız,hiç görülmemiş doğrulayıcı test olarak sunulmaz.',
  'Üç seed önce görüntü içinde ortalandı. Görüntüler üçle çarpılarak bağımsız örnek sayılmadı.',
  '10.000 eşlenmiş görüntü bootstrap tekrarı;FIVES hastalık x kalite,HRF hastalık tabakaları. Noktasal aralıklar gelecekteki seed/hasta kümelenmesi ve çoklu karşılaştırmaları kapsamaz.',
  'Sıfırı kapsayan aralık eşitlik/eşdeğerlik kanıtı değildir. Precision artışı recall ve ince damar yakalama ile birlikte okunmalıdır.',
  'HRF’de aynı kalite etiketleri bulunmadığı için genel dış aktarım,düşük kaliteye özgü nedensel etki olarak yorumlanmaz.',
  'Eski71 tam eğitim ve yeni6 eğitim kayıtları değiştirilmedi;bu77 eğitim tek bir homojen karşılaştırma değildir.','',
  'DENETİM',f"{audit['independent_prediction_rows']} görüntü/model satırı bağımsız OpenCV piksel/EDT/iskelet/component hesaplarıyla doğrulandı.",
  f"{audit['all_group_seed_mean_effect_SD_checks']} grup/seed/etki/SD kontrolü ve {audit['independent_key_contrast_bootstrap_CIs']} temel güven aralığı yeniden hesaplandı.",
  'Best/final checkpoint ve alias hashleri,veri/FOV/normalizasyon kimlikleri ve kaynaklar bağlandı. Önceki kontrolün bir FIVES ve bir HRF tahmini byte düzeyinde tekrar üretildi. Bütün sonuçlar korundu.']
 (OUT/'SONUC.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 for p,h in read(OUT/'INPUTS.json')['protected_before'].items():assert sha(p)==h,p
 outputs={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='STATUS.json'}
 write(OUT/'FINAL_VERIFICATION.json',dict(status='COMPLETE_VERIFIED_TEST_AND_HRF',completed_utc=now.isoformat(),models=6,prediction_rows=1470,prediction_bundles=12,all_1470_rows_independently_checked=True,protected_inputs_unchanged=True,training_started=False,optimizer_steps=0,TTA=False,output_sha256=outputs))
 p=OUT/'STATUS.json';p.write_text(json.dumps(dict(stage='COMPLETE_VERIFIED',completed_utc=now.isoformat(),elapsed_seconds=elapsed,summary=str(OUT/'SUMMARY.json')),indent=2),encoding='utf-8')
 print(json.dumps(dict(status='COMPLETE_VERIFIED_TEST_AND_HRF',elapsed_seconds=elapsed,summary=summary),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
