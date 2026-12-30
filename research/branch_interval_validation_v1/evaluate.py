"""Validation-only matched checkpoint evaluation; append-only outputs, no training."""
from pathlib import Path
import sys, json, csv, hashlib, math, time, gc
from datetime import datetime, timezone
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'benchmark'))
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from research.branch_interval_diagnostic_v1.diagnose import masks_to_paths, run_lengths
from research.branch_interval_v1.endpoints import topology_endpoints, synthetic_checks as topology_checks
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
from research.final_eval_v1.statistics import bootstrap_cells, combine_cells

ARMS = ('baseline','clce','scnp_joint','branch_point','branch_interval')
SEEDS = (23,42,7)
METRICS = ('dice','precision','recall','cldice','skeleton_recall',
           'missed_core_fraction','long_missed_fraction_ge8','missed_run_share_ge8',
           'longest_missed_run','fp_component_merge_proxy','component_count_abs_error',
           'hole_count_abs_error','long_missed_fraction_ge3','long_missed_fraction_ge16')
CONTRASTS = tuple((arm,'baseline') for arm in ARMS[1:]) + (('branch_interval','branch_point'),('branch_interval','clce'),('branch_interval','scnp_joint'))
DIAG = ROOT/'artifacts/branch_interval_diagnostic_v1_2026-11-27'
OUT = ROOT/'artifacts/branch_interval_validation_v1_2026-11-28'


def require(ok, message):
    if not ok: raise RuntimeError(message)


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as f: json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def csvwrite(path, values):
    with Path(path).open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(values[0])); w.writeheader(); w.writerows(values)


def progress(stage, **extra):
    state = dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
    (OUT/'STATUS.json').write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(state), flush=True)


def score(prob, gt, graph):
    require(prob.dtype == np.uint8 and prob.shape == gt.shape, 'Invalid probability grid')
    sk, junction, paths = graph; pred = prob >= 128
    tp = int(np.count_nonzero(pred & gt)); fp = int(np.count_nonzero(pred & ~gt)); fn = int(np.count_nonzero(~pred & gt))
    ps = skeletonize(pred, method='zhang')
    cp = np.count_nonzero(ps & gt)/max(1, int(ps.sum()))
    cr = np.count_nonzero(sk & pred)/max(1, int(sk.sum()))
    lengths = []
    for coords, cycle in paths:
        lengths.extend(run_lengths(~pred[coords[:,0],coords[:,1]], cycle).tolist())
    lengths = np.asarray(lengths, dtype=np.int64)
    core = sk & ~junction
    labels, n = ndi.label(core & ~pred, structure=np.ones((3,3), bool))
    independent = np.bincount(labels.ravel())[1:]
    require(np.array_equal(np.sort(lengths), np.sort(independent)), 'Ordered runs disagree with independent connected components')
    total_core = int(core.sum()); missing = int(lengths.sum())
    result = dict(tp=tp,fp=fp,fn=fn,dice=2*tp/max(1,2*tp+fp+fn),
        precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
        cldice=2*cp*cr/max(1e-15,cp+cr), skeleton_recall=cr,
        core_points=total_core, missed_core_points=missing,
        missed_core_fraction=missing/max(1,total_core), missed_runs=len(lengths),
        longest_missed_run=int(lengths.max()) if len(lengths) else 0,
        junction_points=int(junction.sum()), skeleton_points=int(sk.sum()))
    for threshold in (3,8,16):
        points=int(lengths[lengths>=threshold].sum())
        result['long_missed_points_ge'+str(threshold)] = points
        result['long_missed_fraction_ge'+str(threshold)] = points/max(1,total_core)
        result['missed_run_share_ge'+str(threshold)] = points/max(1,missing)
    result.update(topology_endpoints(pred,gt))
    require(all(np.isfinite(v) for v in result.values()), 'Nonfinite endpoint')
    return result


def selfcheck():
    topology = topology_checks()
    gt = np.zeros((32,32),bool); gt[16,3:27]=True
    graph=masks_to_paths(gt)
    perfect=score(gt.astype(np.uint8)*255,gt,graph)
    require(perfect['dice']==1 and perfect['cldice']==1 and perfect['long_missed_fraction_ge8']==0,'Perfect-mask check')
    missing=gt.copy();missing[16,9:17]=False
    a=score(missing.astype(np.uint8)*255,gt,graph)
    require(a['longest_missed_run']==8 and a['missed_runs']==1 and a['long_missed_points_ge8']==8 and a['long_missed_fraction_ge8']==8/24,'Eight-point gap accounting')
    fragmented=gt.copy();fragmented[16,[4,7,10,13,16,19,22,25]]=False
    b=score(fragmented.astype(np.uint8)*255,gt,graph)
    require(a['dice']==b['dice'] and b['long_missed_points_ge8']==0,'Same FN count, different error order')
    empty=score(np.zeros_like(gt,dtype=np.uint8),np.zeros_like(gt),masks_to_paths(np.zeros_like(gt)))
    require(all(np.isfinite(x) for x in empty.values()),'Empty-mask finite values')
    # A constant within-stratum paired difference must have exactly that point/CI.
    z=np.array([[.2,.3],[.4,.5],[.6,.7],[.8,.9]])
    ob,dr,sz=bootstrap_cells(z,np.array(['A','A','D','D']),n=1000,seed=28)
    point,samples=combine_cells(ob,dr,sz)
    require(np.allclose(samples[:,1]-samples[:,0],.1,rtol=0,atol=1e-14) and abs(point[1]-point[0]-.1)<1e-14,'Paired bootstrap lost pairing')
    return dict(status='PASS', endpoint_cases=4, paired_bootstrap_cases=1, topology=topology,
        every_real_row_independently_verified='Ordered-path missed-run multiset equals missed-core connected-component sizes')


def registry():
    status_path=ROOT/'operations/branch_interval_full_v2_2026-11-28/STATUS.json'
    status=read(status_path)
    require(status['state']=='COMPLETE' and len(status['completed'])==12,'Full training incomplete')
    base_path=ROOT/'artifacts/quality_conditioning_v1/architecture_validation_v1/registry/REGISTRY.json'
    bases=[r for r in read(base_path)['records'] if r['arm']=='A2']
    require({r['seed'] for r in bases}==set(SEEDS),'Baseline seeds differ')
    protected={str(status_path):sha(status_path),str(base_path):sha(base_path)}
    selected=[]
    for entry in bases+status['completed']:
        arm='baseline' if entry['arm']=='A2' else entry['arm'];run=Path(entry['run']);seed=entry['seed']
        summary=read(run/'training_summary.json');val=rows(run/'val_metrics.csv');opt=rows(run/'optimizer_steps.csv')
        require(summary['last_epoch']==70 and all([int(x['epoch']) for x in a]==list(range(1,71)) for a in (val,opt)),'Incomplete epochs')
        totals={k:sum(int(r[k]) for r in opt) for k in ('attempts','successful_updates','amp_skipped')}
        summary_totals=summary['optimizer_step_totals'] if arm=='baseline' else summary['optimizer_totals']
        require(summary['status']=='NORMAL_COMPLETION' and summary['normal_exit']==0,'Run did not exit normally')
        require(totals==summary_totals and totals['attempts']==8400 and totals['successful_updates']+totals['amp_skipped']==8400,'Optimizer budget differs')
        ckdir=run/('FIVES/CE_DiceLoss' if arm=='baseline' else 'FIVES/BranchObjective')
        pointer=read(ckdir/'resume.json');best=ckdir/'checkpoint-best.pth';final=ckdir/'checkpoint-epoch70.pth'
        require(pointer['last']['epoch']==70 and pointer['best']['epoch']==entry['best_epoch'],'Checkpoint pointer differs')
        require(sha(best)==entry['best_sha256'] and sha(final)==entry['final_sha256'],'Checkpoint alias changed')
        require(sha(ckdir/pointer['best']['file'])==entry['best_sha256'] and sha(ckdir/pointer['last']['file'])==entry['final_sha256'],'Journal checkpoint differs')
        identity=read(run/'run_identity.json');cfg=identity['config']
        require(cfg['seed']==seed and cfg['random_seed']==55 and cfg['epochs']==70 and cfg['size']==512 and cfg['batch_size']==4 and not cfg['tta'] and not cfg['clahe'],'Run identity differs')
        for p in (run/'config.yaml',run/'run_identity.json',run/'training_summary.json',run/'val_metrics.csv',run/'optimizer_steps.csv',ckdir/'resume.json',best,final): protected[str(p)]=sha(p)
        sources=cfg['branch']['sources'] if arm!='baseline' else entry['source_files']
        for p,h in sources.items():
            require(sha(p)==h,'Bound source changed: '+p);protected[p]=h
        trace=val if arm=='baseline' else summary['traces']
        base=next(x for x in bases if x['seed']==seed)
        require(all(int(a['epoch'])==int(b['epoch']) and int(a['draws'])==480 and a['draw_order_sha256']==b['draw_order_sha256'] and a['geometry_sha256']==b['geometry_sha256'] for a,b in zip(trace,base['traces'])),'Training data pairing differs')
        selected.append(dict(arm=arm,seed=seed,run=str(run),checkpoint=str(best),checkpoint_sha256=entry['best_sha256'],best_epoch=entry['best_epoch'],
            expected_metrics=next(r for r in val if int(r['epoch'])==entry['best_epoch']),optimizer_totals=totals))
    require({(r['arm'],r['seed']) for r in selected}=={(a,s) for a in ARMS for s in SEEDS},'Incomplete 5x3 evaluation matrix')
    return selected,protected


def analyze(allrows,names,metadata):
    index={(r['arm'],r['seed'],r['file']):r for r in allrows}
    require(len(index)==1800 and len(allrows)==1800,'Expected120x3x5 unique image rows')
    values=np.array([[[[index[(arm,seed,name)][k] for k in METRICS] for arm in ARMS] for seed in SEEDS] for name in names],dtype=np.float64)
    require(values.shape==(120,3,5,len(METRICS)) and np.isfinite(values).all(),'Bad analysis shape')
    averaged=values.mean(1)
    disease=np.array([metadata[n]['disease'] for n in names]);bad=np.array([int(metadata[n]['any_bad']) for n in names])
    labels=np.array([d+'|'+str(q) for d,q in zip(disease,bad)])
    groups={'all':np.ones(120,bool),'bad':bad==1,'good':bad==0}
    for d in ('A','D','G','N'):
        groups[d]=disease==d
        for q in (0,1):groups[d+'|'+str(q)]=(disease==d)&(bad==q)
    for attribute in ('IC','Blur','LC'):groups[attribute+'_defect']=np.array([int(metadata[n][attribute])==0 for n in names])
    descriptions=[];effects=[];standardized=[];gaps=[]
    for group,mask in groups.items():
        count=int(mask.sum())
        if count==0:continue
        ob,dr,sz=bootstrap_cells(averaged[mask].reshape(count,-1),labels[mask],n=10000,seed=20261128)
        pt,draw=combine_cells(ob,dr,sz);pt=pt.reshape(5,-1);draw=draw.reshape(10000,5,-1)
        for j,k in enumerate(METRICS):
            for i,arm in enumerate(ARMS):
                se=values[mask,:,i,j].mean(0)
                descriptions.append(dict(group=group,metric=k,arm=arm,n_images=count,mean=float(pt[i,j]),seed_means=se.tolist(),seed_SD=float(se.std(ddof=1)),
                    ci_low=float(np.quantile(draw[:,i,j],.025)) if count>1 else None,ci_high=float(np.quantile(draw[:,i,j],.975)) if count>1 else None))
            for first,second in CONTRASTS:
                i,h=ARMS.index(first),ARMS.index(second);samp=draw[:,i,j]-draw[:,h,j];sd=(values[mask,:,i,j]-values[mask,:,h,j]).mean(0)
                effects.append(dict(group=group,metric=k,contrast=first+'-'+second,n_images=count,estimate=float(pt[i,j]-pt[h,j]),
                    ci_low=float(np.quantile(samp,.025)) if count>1 else None,ci_high=float(np.quantile(samp,.975)) if count>1 else None,
                    seed_effects=sd.tolist(),seed_effect_SD=float(sd.std(ddof=1)),cell_counts=sz,sparse_cell_warning=min(sz.values())<10))
    ob,dr,sz=bootstrap_cells(averaged.reshape(120,-1),labels,n=10000,seed=20261128)
    for q in (0,1):
        required=[d+'|'+str(q) for d in ('A','D','G','N')];missing=[x for x in required if x not in sz]
        if missing:
            standardized.append(dict(quality=q,available=False,missing_cells=missing));continue
        pt,draw=combine_cells(ob,dr,sz,required,equal=True);pt=pt.reshape(5,-1);draw=draw.reshape(10000,5,-1)
        for first,second in CONTRASTS:
            for k in ('dice','cldice','long_missed_fraction_ge8','fp_component_merge_proxy'):
                i,h,j=ARMS.index(first),ARMS.index(second),METRICS.index(k);samp=draw[:,i,j]-draw[:,h,j]
                standardized.append(dict(quality=q,available=True,contrast=first+'-'+second,metric=k,estimate=float(pt[i,j]-pt[h,j]),ci_low=float(np.quantile(samp,.025)),ci_high=float(np.quantile(samp,.975)),cell_counts={x:sz[x] for x in required},sparse_cell_warning=min(sz[x] for x in required)<10))
    qp={q:combine_cells(ob,dr,sz,[x for x in sz if x.endswith('|'+str(q))]) for q in (0,1)}
    gappt=(qp[1][0]-qp[0][0]).reshape(5,-1);gapdraw=(qp[1][1]-qp[0][1]).reshape(10000,5,-1)
    for first,second in CONTRASTS:
        i,h,j=ARMS.index(first),ARMS.index(second),METRICS.index('dice');samp=gapdraw[:,i,j]-gapdraw[:,h,j]
        gaps.append(dict(contrast=first+'-'+second,estimate=float(gappt[i,j]-gappt[h,j]),ci_low=float(np.quantile(samp,.025)),ci_high=float(np.quantile(samp,.975))))
    return dict(status='EXPLORATORY_VALIDATION_ANALYSIS',arms=list(ARMS),seeds=list(SEEDS),n_images=120,bad_images=28,good_images=92,
        bootstrap_replicates=10000,bootstrap_seed=20261128,descriptive=descriptions,effects=effects,disease_standardized=standardized,quality_gap_reduction=gaps,
        uncertainty='Pointwise disease x quality stratified paired image bootstrap after averaging three fixed seeds; not simultaneous intervals, not patient clustered, not uncertainty over future training runs.',
        confirmatory_p_values=False,clinical_noninferiority_claim=False)


def report_markdown(result):
    ds=result['descriptive'];ef=result['effects']
    def d(arm,group,metric):return next(x for x in ds if x['arm']==arm and x['group']==group and x['metric']==metric)['mean']
    def e(contrast,group,metric):return next(x for x in ef if x['contrast']==contrast and x['group']==group and x['metric']==metric)
    def effect(x,scale=100):return f"{x['estimate']*scale:+.4f} [{x['ci_low']*scale:+.4f}, {x['ci_high']*scale:+.4f}]"
    lines=['# FIVES: dal aralığı tam seri sonrası validation karşılaştırması','',
        'Tarih: 28 Kasım 2026. Kapsam: sabit split55 validation120; 28 düşük, 92 yüksek kaliteli görüntü. Beş kol × üç seed = 1800 görüntü-model değerlendirmesi. Yeni eğitim, resmî test veya TTA yapılmadı.','',
        '## Sonuçların kapsamı','',
        'Checkpoint seçimi değiştirilmedi: her koşunun legacy validation F1 ile önceden seçilmiş best checkpoint’i kullanıldı. Yeni sonuçlara bakarak epoch, eşik veya kayıp katsayısı seçilmedi. Daha önce görülen validation ortalamalarından sonra tanımlanan bu analiz keşifseldir; ileriye dönük doğrulama değildir.','',
        'Görüntü başına üç seed skoru ortalanır, sonra aynı görüntüdeki yöntem farkı hesaplanır. Güven aralıkları hastalık × kalite tabakalarında 10.000 eşleştirilmiş görüntü bootstrap tekrarından gelir. Seed tekrarları görüntü sayısını artırmaz. Aralıklar noktasaldır; çoklu karşılaştırmaya göre eşzamanlı değildir. Hasta kimliği ile bağımsızlık gösterilmediğinden hasta düzeyinde çıkarım yapılamaz.','',
        '## Dice ortalamaları','',
        '| Kol | Genel Dice (%) | Düşük kalite Dice (%) | Yüksek kalite Dice (%) | clDice (%) |',
        '|---|---:|---:|---:|---:|']
    for arm in ARMS:lines.append(f"| {arm} | {100*d(arm,'all','dice'):.4f} | {100*d(arm,'bad','dice'):.4f} | {100*d(arm,'good','dice'):.4f} | {100*d(arm,'all','cldice'):.4f} |")
    lines+=['','## Eşleştirilmiş farklar','',
        'Dice farkları yüzde puandır; köşeli parantezler %95 koşullu güven aralığıdır. Sıfırı kapsayan aralık üstünlük veya eşdeğerlik kanıtı değildir.','',
        '| Karşılaştırma | Düşük kalite Dice farkı | Genel Dice farkı | Yüksek kalite Dice farkı |','|---|---:|---:|---:|']
    for a,b in CONTRASTS:
        c=a+'-'+b;lines.append(f"| {c} | {effect(e(c,'bad','dice'))} | {effect(e(c,'all','dice'))} | {effect(e(c,'good','dice'))} |")
    lines+=['','## Damar hatalarının bileşimi','',
        'Uzun kaçırılmış bölüm: gerçek maskenin Zhang iskeletinden bağlantı derecesi ≥3 olan kavşak pikselleri çıkarılır; kalan sıralı yollarda en az 8 ardışık kaçırılmış nokta sayılır. Aşağıdaki oran, bu nokta sayısının tüm kavşak dışı iskelet noktalarına bölünmesidir. Böylece yalnız kaçırılmış pikselleri payda yapmanın oluşturabileceği yanıltıcı değişim azaltılır. Bunlar 512 ızgarasındaki noktalar; fiziksel uzunluk veya tüm anatomik damar ağının kopukluk sayısı değildir. 3 ve 16 nokta duyarlılık analizleri CSV/JSON içindedir.','',
        'Yanlış birleşme vekili: yanlış pozitif bir bağlı bileşenin en az iki ayrı gerçek maske bileşenine komşu olmasıdır. Aynı gerçek bileşen içindeki kısa yolları kaçırabilir. Bileşen/delik sayısı hataları da uzamsal eşleşme veya anatomik doğruluk kanıtı değildir.','',
        '| Kol | Düşük kalite uzun kaçırılmış iskelet oranı (%) | Düşük kalite iskelet duyarlılığı (%) | Düşük kalite yanlış birleşme vekili / görüntü |','|---|---:|---:|---:|']
    for arm in ARMS:lines.append(f"| {arm} | {100*d(arm,'bad','long_missed_fraction_ge8'):.4f} | {100*d(arm,'bad','skeleton_recall'):.4f} | {d(arm,'bad','fp_component_merge_proxy'):.4f} |")
    lines+=['','Aralık yöntemi eksi karşılaştırma; oran farkları yüzde puan, yanlış birleşme farkı görüntü başına sayıdır. Uzun kaçırılmış oran ve yanlış birleşme için negatif fark daha az hata demektir.','',
        '| Karşılaştırma | Düşük kalite uzun kaçırılmış oran farkı | Düşük kalite clDice farkı | Düşük kalite yanlış birleşme farkı |','|---|---:|---:|---:|']
    for c in ('branch_interval-baseline','branch_interval-branch_point','branch_interval-clce','branch_interval-scnp_joint'):
        lines.append(f"| {c} | {effect(e(c,'bad','long_missed_fraction_ge8'))} | {effect(e(c,'bad','cldice'))} | {effect(e(c,'bad','fp_component_merge_proxy'),1)} |")
    lines+=['','## Hastalık ve kalite','',
        'Tüm hastalık × kalite hücreleri, görüntü sayıları ve seyrek hücre uyarıları effects.csv/RESULTS.json içindedir. Hastalık ağırlıkları eşitlenen farklar RESULTS.json disease_standardized alanındadır. Eksik hücre varsa tahmin üretilmez. Bu standardizasyon hastalıkla kalite arasındaki ilişkiyi tamamen giderdiği veya nedensel etki ölçtüğü anlamına gelmez.','',
        '## Doğrulama ve kayıtlar','',
        '- Best/final alias ve journal SHA256, run kimliği, 70 sıralı epoch, 8400 girişim/koşu, örnekleme/geometri eşleşmesi doğrulandı.',
        '- Baseline’ın kayıtlı validation olasılıkları checkpoint hash’iyle bağlanarak yeniden kullanıldı; yeni dört kol için yalnız validation çıkarımı yapıldı.',
        '- Her gerçek görüntü-model kaydında sıralı yol üzerinden kaçırılmış bölüm uzunlukları bağımsız bağlı bileşen hesabıyla karşılaştırıldı.',
        '- Kaynak/veri/config/checkpoint dosyaları işlem öncesi ve sonrası SHA256 ile korundu; sonuçlar yeni dizine yazıldı.',
        '- per_image.csv: 1800 satır; descriptive.csv: ortalamalar; effects.csv: eşleştirilmiş farklar; REGISTRY.json/PLAN.json/INPUTS.json: köken; VERIFICATION.json: denetim.',
        '', '## Karar sınırı','',
        'Bu çalışma yeni yöntemin üstünlüğünü, eşdeğerliğini, klinik faydasını veya küresel özgünlüğünü kanıtlamaz. Özellikle aralık–nokta karşılaştırması temel ablasyondur. Sonraki değerlendirmelerde aynı checkpoint ve eşik korunmalıdır. Daha önce FIVES test/HRF sonuçları görüldüğünden sonraki karşılaştırmalar da hiç görülmemiş bağımsız doğrulama olarak sunulamaz. Yeni eğitim veya hiperparametre taraması otomatik başlatılmayacaktır.','']
    (OUT/'RAPOR.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    started=time.monotonic();require(not OUT.exists(),'Fresh output required')
    checks=selfcheck();selected,protected=registry();contract=load_frozen_contract(ROOT)
    names=sorted(contract.val_names);require(len(names)==120 and sum(any(contract.defects[n]) for n in names)==28,'Validation membership differs')
    metadata={r['file']:r for r in rows(ROOT/'data/quality.csv') if r['split']=='train'}
    manifest={r['file']:r for r in rows(ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv')}
    inputs=[];gts=[];graphs=[]
    for name in names:
        image=ROOT/'data/FIVES/train/Original'/name;gtpath=ROOT/'data/FIVES/train/Ground truth'/name
        for p,key in ((image,'image_sha256'),(gtpath,'mask_sha256')):
            require(sha(p)==manifest[name][key],'Frozen validation data changed');protected[str(p)]=manifest[name][key]
        rgb=cv2.cvtColor(cv2.imread(str(image)),cv2.COLOR_BGR2RGB)
        rgb=cv2.resize(rgb,(512,512),interpolation=cv2.INTER_NEAREST)
        gt=cv2.resize(cv2.imread(str(gtpath),0),(512,512),interpolation=cv2.INTER_NEAREST)>127
        inputs.append(np.transpose(rgb.astype(np.float32)/255,(2,0,1)));gts.append(gt);graphs.append(masks_to_paths(gt))
    for p in [ROOT/'data/quality.csv',ROOT/'data/splits/A_raw_seed23_split55/split.json',ROOT/'data/splits/A_raw_seed23_split55/val.csv',ROOT/'data/splits/A_raw_seed23_split55/dataset_order.csv',Path(__file__),ROOT/'research/branch_interval_diagnostic_v1/diagnose.py',ROOT/'research/branch_interval_v1/endpoints.py',ROOT/'research/final_eval_v1/statistics.py',DIAG/'RESULTS.json',DIAG/'per_image.csv']:
        protected[str(p)]=sha(p)
    OUT.mkdir();(OUT/'predictions').mkdir()
    write(OUT/'PLAN.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),scope='validation120 only',new_training_runs=0,optimizer_steps=0,official_test_forward_passes=0,tta=False,
        selected_before_pixel_analysis=True,prior_validation_aggregate_results_already_seen=True,confirmatory=False,threshold='uint8 rint(sigmoid*255)>=128',raw_RGB=True,resize='512 INTER_NEAREST',scaling='/255',
        arm_order=list(ARMS),seed_order=list(SEEDS),metrics=list(METRICS),contrasts=[a+'-'+b for a,b in CONTRASTS],primary_question='Low-quality Dice; interval vs baseline and interval vs point',
        structural_primary_window=8,sensitivity_windows=[3,16],uncertainty='10000 paired image bootstrap stratified disease x quality after averaging three fixed seed scores; conditional and pointwise',
        no_p_values=True,patient_independence_unresolved=True,script_sha256=sha(__file__),selfchecks=checks))
    write(OUT/'REGISTRY.json',selected);write(OUT/'INPUTS.json',dict(names=names,protected_before=protected))
    progress('PREFLIGHT_PASS',models=15,validation_images=120)
    import torch
    from research.quality_conditioning_v1.architecture_validation_v1.model import QualityUnetPlusPlus
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>3*1024**3,'CUDA/free memory check failed')
    old=read(DIAG/'RESULTS.json');oldrows={(int(x['seed']),x['file']):x for x in rows(DIAG/'per_image.csv')}
    allrows=[];receipts=[];consistency=[];new_forwards=0
    for record in sorted(selected,key=lambda r:(ARMS.index(r['arm']),SEEDS.index(r['seed']))):
        arm,seed=record['arm'],record['seed'];t=time.monotonic()
        if arm=='baseline':
            receipt=next(r for r in old['inference'] if r['seed']==seed)
            require(receipt['checkpoint_sha256']==record['checkpoint_sha256'],'Cached baseline uses different checkpoint')
            path=DIAG/f'validation_probabilities_seed{seed}.npz';require(sha(path)==receipt['prediction_sha256'],'Cached probabilities changed')
            protected[str(path)]=receipt['prediction_sha256']
            with np.load(path,allow_pickle=False) as z:
                require(z['files'].tolist()==names,'Baseline prediction names/order differ');probs=z['probabilities'].copy()
        else:
            model=QualityUnetPlusPlus('A2')
            state=torch.load(record['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
            require(int(state['epoch'])==record['best_epoch'],'Loaded epoch differs')
            model.load_state_dict(state['state_dict'],strict=True);del state
            model=model.cuda().eval();require(all(not m.training for m in model.modules()),'Model not eval')
            out=[]
            with torch.inference_mode():
                for start in range(0,120,4):
                    x=torch.from_numpy(np.stack(inputs[start:start+4])).cuda()
                    with torch.autocast(device_type='cuda',enabled=True):p=model(x).sigmoid()
                    a=p.float().cpu().numpy()[:,0]
                    require(np.isfinite(a).all() and a.min()>=0 and a.max()<=1,'Invalid model probabilities')
                    out.extend(np.rint(a*255).astype(np.uint8));new_forwards+=len(a)
            probs=np.stack(out);path=OUT/'predictions'/f'{arm}_seed{seed}.npz'
            with path.open('xb') as f:np.savez_compressed(f,files=np.array(names),probabilities=probs)
            del model,x,p;gc.collect();torch.cuda.empty_cache()
        require(probs.shape==(120,512,512) and probs.dtype==np.uint8,'Invalid probability archive')
        current=[]
        for name,prob,gt,graph in zip(names,probs,gts,graphs):
            row=dict(arm=arm,seed=seed,file=name,group='bad' if any(contract.defects[name]) else 'good',disease=metadata[name]['disease'],**score(prob,gt,graph))
            require((row['group']=='bad')==bool(int(metadata[name]['any_bad'])),'Quality label mismatch')
            if arm=='baseline':
                saved=oldrows[(seed,name)]
                for key in ('dice','cldice','precision','recall','skeleton_recall','longest_missed_run','missed_runs','missed_run_share_ge8'):
                    require(abs(row[key]-float(saved[key]))<1e-12,'Baseline recomputation mismatch: '+key)
            allrows.append(row);current.append(row)
        if arm!='baseline':
            mapping={'image_dice':('dice',None),'image_bad_dice':('dice','bad'),'image_good_dice':('dice','good'),'image_precision':('precision',None),'image_cldice':('cldice',None),'image_merge':('fp_component_merge_proxy',None)}
            deviations={}
            for saved,(metric,group) in mapping.items():
                mean=float(np.mean([r[metric] for r in current if group is None or r['group']==group]));delta=mean-float(record['expected_metrics'][saved]);deviations[saved]=delta
                tolerance=0.05 if metric=='fp_component_merge_proxy' else 0.00005
                require(abs(delta)<=tolerance,'Inference/recorded validation mismatch: '+str((arm,seed,saved,delta)))
            consistency.append(dict(arm=arm,seed=seed,differences=deviations,note='Sorted deterministic inference order may change AMP rounding at threshold; fixed training-selected checkpoint'))
        receipts.append(dict(arm=arm,seed=seed,checkpoint_sha256=record['checkpoint_sha256'],prediction_path=str(path),prediction_sha256=sha(path),cached=arm=='baseline',elapsed_seconds=time.monotonic()-t))
        progress('MODEL_COMPLETE',arm=arm,seed=seed,models_completed=len(receipts),models_total=15)
    csvwrite(OUT/'per_image.csv',allrows)
    result=analyze(allrows,names,metadata)
    result.update(inference=receipts,new_validation_forward_passes=new_forwards,new_training_runs=0,optimizer_steps=0,official_test_forward_passes=0,tta=False,elapsed_seconds=time.monotonic()-started)
    write(OUT/'RESULTS.json',result)
    csvwrite(OUT/'descriptive.csv',[{**x,'seed_means':json.dumps(x['seed_means'])} for x in result['descriptive']])
    csvwrite(OUT/'effects.csv',[{**x,'seed_effects':json.dumps(x['seed_effects']),'cell_counts':json.dumps(x['cell_counts'])} for x in result['effects']])
    report_markdown(result)
    for path,expected in protected.items():require(sha(path)==expected,'Protected file changed: '+path)
    verification=dict(status='PASS',models=15,rows=1800,independent_run_length_verifications=1800,baseline_cached_rows_recomputed=360,
        protected_files_verified=len(protected),protected_inputs_unchanged=True,best_final_checkpoints_verified=30,all_training_traces_paired=True,
        new_training_runs=0,optimizer_steps=0,new_validation_forward_passes=new_forwards,official_test_forward_passes=0,
        selfchecks=checks,inference_vs_training_consistency=consistency,elapsed_seconds=time.monotonic()-started,
        output_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='STATUS.json'})
    write(OUT/'VERIFICATION.json',verification)
    progress('COMPLETE',models=15,rows=1800,seconds=verification['elapsed_seconds'])


if __name__=='__main__':
    try: main()
    except Exception as error:
        if OUT.exists():progress('FAILED',error=repr(error))
        raise
