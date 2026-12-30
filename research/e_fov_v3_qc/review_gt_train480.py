"""Derived review of fixed E512 FOV/GT QC; no source or audit edits."""
import json
from pathlib import Path
import sys

from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'benchmark'))
from utils.split_manifest import file_sha256,require

AUDIT=ROOT/'artifacts/qc/E_fov_v3_train480_gt_audit_v1'
OUT=ROOT/'artifacts/qc/E_fov_v3_train480_gt_audit_v1_review'


def main():
    require(not OUT.exists(),'Review output exists; no overwrite')
    require(not (AUDIT/'INCOMPLETE.txt').exists(),'GT QC not complete')
    meta=json.loads((AUDIT/'GT_QC_ONLY.json').read_text(encoding='utf-8'))
    require(meta['generation_status']=='complete' and meta['n_pairs']==480,'Incomplete GT QC')
    for relative,expected in meta['output_sha256'].items():
        path=AUDIT/relative
        require(path.resolve().is_relative_to(AUDIT.resolve()) and not path.is_symlink() and
                file_sha256(path)==expected,f'GT QC output changed: {relative}')
    records=json.loads((AUDIT/'records.json').read_text(encoding='utf-8'))
    deep=[r for r in records if r['containment']['outside_more_than_2px512']]
    frame=[r for r in deep if r['containment']['deep_on_outer_frame']]
    away=[r for r in deep if r['containment']['deep_away_from_outer_frame']]
    OUT.mkdir(exist_ok=False)
    for page in range((len(deep)+3)//4):
        group=deep[page*4:page*4+4]
        canvas=Image.new('RGB',(1152,414*len(group)),(12,15,22))
        for index,record in enumerate(group):
            with Image.open(AUDIT/record['board']) as im:
                canvas.paste(im.crop((0,0,1536,552)).resize((1152,414)),(0,index*414))
        with (OUT/f'deep_contact_{page+1}.png').open('xb') as stream:canvas.save(stream,format='PNG')
    for page in range((len(frame)+3)//4):
        group=frame[page*4:page*4+4]
        canvas=Image.new('RGB',(1152,414*len(group)),(12,15,22))
        for index,record in enumerate(group):
            with Image.open(AUDIT/record['board']) as im:
                canvas.paste(im.crop((0,552,1536,1104)).resize((1152,414)),(0,index*414))
        with (OUT/f'frame_ROI_{page+1}.png').open('xb') as stream:canvas.save(stream,format='PNG')
    report=dict(purpose='spatial description only; no GT cleanup, FOV changes or training release',
        audit_manifest_sha256=file_sha256(AUDIT/'GT_QC_ONLY.json'),candidate_status_unchanged=meta['candidate_status'],
        all_QC_output_hashes_match=True,n_pairs=480,totals=meta['totals'],
        images_with_outside=meta['images_with_outside'],images_with_deep_outside=len(deep),
        deep_on_frame_files=[r['file'] for r in frame],deep_away_from_frame_files=[r['file'] for r in away],
        spatial_records=[dict(file=r['file'],**r['containment']) for r in records if r['containment']['outside_pixels']],
        alpha_records=[dict(file=r['file'],**r['GT_source_info']) for r in records if 'alpha_min' in r['GT_source_info']],
        sentinel_records={r['file']:r['containment'] for r in records if r['file'] in ('353_G.png','222_D.png','404_G.png','588_N.png')},
        training_approved=False)
    with (OUT/'spatial_analysis.json').open('x',encoding='utf-8') as stream:
        json.dump(report,stream,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k!='spatial_records'},indent=2,ensure_ascii=False))


if __name__=='__main__':main()
