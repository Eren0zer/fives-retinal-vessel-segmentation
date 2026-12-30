"""Create compact review sheets from completed RGB-only audit outputs."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'benchmark'))
from utils.split_manifest import file_sha256,require

AUDIT=ROOT/'artifacts/qc/E_fov_v3_train480_rgb_audit_v1'
OUT=ROOT/'artifacts/qc/E_fov_v3_train480_rgb_audit_v1_review'


def main():
    require(not OUT.exists(),'Review output already exists; no overwrite')
    require(not (AUDIT/'INCOMPLETE.txt').exists(),'Audit unfinished')
    meta=json.loads((AUDIT/'AUDIT_ONLY.json').read_text(encoding='utf-8'))
    require(meta['generation_status']=='complete' and meta['n_images']==480,'Audit incomplete')
    for relative,expected in meta['output_sha256'].items():
        path=AUDIT/relative
        require(path.resolve().is_relative_to(AUDIT.resolve()) and not path.is_symlink() and
                file_sha256(path)==expected,f'Audit output changed: {relative}')
    records=json.loads((AUDIT/'records.json').read_text(encoding='utf-8'))
    require(len(records)==len({r['file'] for r in records})==480,'Membership changed')
    for record in records:
        with Image.open(AUDIT/record['mask']) as im:
            mask=np.asarray(im)>127
        import hashlib
        require(hashlib.sha256(mask.tobytes()).hexdigest()==record['fov_trace']['mask_sha256'],
                'Saved bool mask differs from trace')
    OUT.mkdir(exist_ok=False)
    font=ImageFont.load_default(size=13)
    for page in range(8):
        canvas=Image.new('RGB',(1280,1800),(12,15,22));draw=ImageDraw.Draw(canvas)
        for index,record in enumerate(records[page*60:page*60+60]):
            x,y=(index%5)*256,(index//5)*150
            with Image.open(AUDIT/record['board']) as im:
                original=im.crop((0,32,384,416)).resize((128,128))
                overlay=im.crop((384,32,768,416)).resize((128,128))
            canvas.paste(original,(x,y+22));canvas.paste(overlay,(x+128,y+22))
            color='orange' if record['priority_review'] else 'white'
            draw.text((x+2,y+2),f'{record["file"]} | {record["fov_trace"].get("fov_fraction",0):.2%}',font=font,fill=color)
        with (OUT/f'contact_{page+1}.png').open('xb') as stream:canvas.save(stream,format='PNG')
    priority=[r for r in records if r['priority_review']]
    for page in range((len(priority)+4)//5):
        group=priority[page*5:page*5+5]
        canvas=Image.new('RGB',(1152,416*len(group)),(12,15,22))
        for row,record in enumerate(group):
            with Image.open(AUDIT/record['board']) as im:canvas.paste(im,(0,row*416))
        with (OUT/f'priority_{page+1}.png').open('xb') as stream:canvas.save(stream,format='PNG')
    def value(record,key,default=0):
        return record['fov_trace'].get(key,default)
    minimum=min(records,key=lambda r:value(r,'fov_fraction'))
    maximum=max(records,key=lambda r:value(r,'fov_fraction'))
    analysis=dict(audit_manifest_sha256=file_sha256(AUDIT/'AUDIT_ONLY.json'),
        membership_count=len(records),screening_pass=meta['screening_pass'],blocked_files=meta['blocked_files'],
        reference_fit16_matches=meta['reference_fit16_matches'],
        flag_counts=meta['inspection_flag_counts'],
        min_area=dict(file=minimum['file'],fraction=value(minimum,'fov_fraction')),
        max_area=dict(file=maximum['file'],fraction=value(maximum,'fov_fraction')),
        supported_sector_counts={str(k):sum(value(r,'supported_sectors')==k for r in records)
                                 for k in sorted({value(r,'supported_sectors') for r in records})},
        priority=[dict(file=r['file'],flags=r['inspection_flags'],area=value(r,'fov_fraction'),
            completion_fraction=r['completion_fraction'],supported_sectors=value(r,'supported_sectors'),
            raw_p90=value(r,'raw_boundary_p90_px512'),hull_p90=value(r,'boundary_residual_p90_px512'),
            board=str(AUDIT/r['board'])) for r in records if r['priority_review']],
        all_saved_mask_hashes_match=True,all_audit_output_hashes_match=True,
        GT_read=False,augmentation_applied=False,training_approved=False)
    with (OUT/'analysis.json').open('x',encoding='utf-8') as stream:
        json.dump(analysis,stream,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(analysis,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
