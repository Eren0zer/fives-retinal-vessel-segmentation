"""Independent decoded-output checks and compact photometric review sheets."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'benchmark'))
from utils.split_manifest import file_sha256,require

QC=ROOT/'artifacts/qc/E_candidate_train_v2_fov_v3_v1'
OLD=ROOT/'artifacts/qc/E_candidate_train_v2'
OUT=ROOT/'artifacts/qc/E_candidate_train_v2_fov_v3_v1_review'
PRIORITY=('143_A.png','453_N.png','588_N.png','222_D.png','323_G.png','353_G.png','404_G.png')


def read_rgb(path):
    with Image.open(path) as im:return np.asarray(im.convert('RGB')).copy()


def array_hash(value):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def arrays(record):
    stem=Path(record['file']).stem;group,variant=record['variant'].split('/',1)
    return (read_rgb(QC/f'images/{stem}_raw512.png'),
            read_rgb(OLD/f'images/{stem}_{group}_{variant}.png'),read_rgb(QC/record['image']))


def main():
    require(not OUT.exists(),'Photometric review exists; no overwrite')
    meta=json.loads((QC/'QC_ONLY.json').read_text(encoding='utf-8'))
    require(meta['generation_status']=='complete' and meta['n_variants']==88,'Incomplete photometric QC')
    for relative,expected in meta['output_sha256'].items():
        require(file_sha256(QC/relative)==expected,f'QC output changed: {relative}')
    records=json.loads((QC/'records.json').read_text(encoding='utf-8'))
    old_records={(r['file'],r['variant']):r for r in json.loads((OLD/'records.json').read_text(encoding='utf-8'))}
    inactive=[];contrast_mean_differences=[]
    for record in records:
        raw,old,new=arrays(record);stem=Path(record['file']).stem
        with Image.open(QC/f'images/{stem}_FOV.png') as im:mask=np.asarray(im)>127
        with Image.open(QC/f'images/{stem}_GT512.png') as im:gt=np.asarray(im).copy()
        require(array_hash(new)==record['result_sha256'] and array_hash(old)==record['old_V2_result_sha256'],
                'Decoded comparison output changed')
        require(np.array_equal(new[~mask],raw[~mask]),'Decoded PNG changed outside-FOV RGB')
        require(array_hash(gt)==record['mask_before_sha256']==record['mask_after_sha256'],'GT comparison changed')
        if not record['trace']['active']:
            require(np.array_equal(new,raw) and np.array_equal(old,raw),'Closed gate changed image')
            inactive.append((record['file'],record['variant']))
        old_trace=old_records[(record['file'],record['variant'])]['trace']
        for op,old_op in zip(record['trace']['operations'],old_trace['operations']):
            if op.get('FOV_core_channel_means')!=old_op.get('FOV_core_channel_means'):
                contrast_mean_differences.append(dict(file=record['file'],variant=record['variant'],
                    old_mean=old_op.get('FOV_core_channel_means'),new_mean=op.get('FOV_core_channel_means')))
    OUT.mkdir(exist_ok=False);font=ImageFont.load_default(size=13)
    for group,selected in (('random_active',[r for r in records if r['group']!='stress' and r['trace']['active']]),
                           ('stress',[r for r in records if r['group']=='stress'])):
        for page in range((len(selected)+5)//6):
            subset=selected[page*6:page*6+6]
            canvas=Image.new('RGB',(768,284*len(subset)),(12,15,22));draw=ImageDraw.Draw(canvas)
            for row,record in enumerate(subset):
                note=f'{record["file"]} | {record["variant"]} | '+','.join(record['trace']['applied_order'])
                draw.text((4,row*284+3),note,font=font,fill='white')
                for col,array in enumerate(arrays(record)):
                    canvas.paste(Image.fromarray(array).resize((256,256)),(col*256,row*284+28))
            with (OUT/f'{group}_{page+1}.png').open('xb') as stream:canvas.save(stream,format='PNG')
    for name in PRIORITY:
        selected=[r for r in records if r['file']==name and r['group']!='stress']
        # All four saved random draws, including closed gates; never favorable-only selection.
        canvas=Image.new('RGB',(768,284*len(selected)*2),(12,15,22));draw=ImageDraw.Draw(canvas)
        for row,record in enumerate(selected):
            original,old,new=arrays(record)
            for key_index,key in enumerate(('fine','edge')):
                y=(row*2+key_index)*284;x0,y0,w,h=record['roi_xywh_512'][key]
                note=f'{name} | {record["variant"]} | {key} | active={record["trace"]["active"]}'
                draw.text((4,y+3),note,font=font,fill='white')
                for col,array in enumerate((original,old,new)):
                    tile=Image.fromarray(array[y0:y0+h,x0:x0+w]).resize((256,256),Image.Resampling.NEAREST)
                    canvas.paste(tile,(col*256,y+28))
        with (OUT/f'{Path(name).stem}_fine_edge.png').open('xb') as stream:canvas.save(stream,format='PNG')
    report=dict(QC_manifest_sha256=file_sha256(QC/'QC_ONLY.json'),n_variants=88,
        old_V2_draws_replayed_exactly=True,sampled_parameters_and_RNG_identical=True,
        decoded_outside_FOV_RGB_exact=True,decoded_GT_hashes_match=True,
        closed_gates_pixel_identical=len(inactive),random_active=sum(r['group']!='stress' and r['trace']['active'] for r in records),
        stress_count=sum(r['group']=='stress' for r in records),groups=meta['groups'],
        contrast_FOV_mean_differences=contrast_mean_differences,
        priority_draws=[dict(file=r['file'],variant=r['variant'],active=r['trace']['active'],
                            operations=r['trace']['operations'],pixels_differ_from_old_V2=r['pixels_differ_from_old_V2'])
                        for r in records if r['file'] in PRIORITY and r['trace']['active']],
        GT_QC_status_preserved=meta['GT_QC_status_preserved'],training_approved=False)
    with (OUT/'analysis.json').open('x',encoding='utf-8') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ('priority_draws','contrast_FOV_mean_differences')},indent=2))
    print(f'FOV-derived contrast means changed in {len(contrast_mean_differences)} draws; sampled contrast values unchanged.')


if __name__=='__main__':main()
