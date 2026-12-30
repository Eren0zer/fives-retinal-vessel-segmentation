"""Derived review sheets only; never alter immutable QC generation outputs."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
from ed_qc_common import array_hash, contour_overlay, file_sha256, write_json, require

QC = ROOT/'artifacts/qc/E_fov_v3_train16_v1'
OUT = ROOT/'artifacts/qc/E_fov_v3_train16_v1_review'


def main():
    require(not OUT.exists(), 'Review output exists; no overwrite')
    meta = json.loads((QC/'QC_ONLY.json').read_text(encoding='utf-8'))
    for name, expected in meta['output_sha256'].items():
        require(file_sha256(QC/name) == expected, f'QC output changed: {name}')
    records = json.loads((QC/'records.json').read_text(encoding='utf-8'))
    OUT.mkdir(exist_ok=False)
    for page in range(4):
        canvas = Image.new('RGB', (1056, 4*392))
        for row, record in enumerate(records[page*4:page*4+4]):
            with Image.open(QC/record['board']) as im:
                canvas.paste(im.crop((0, 64, 1584, 652)).resize((1056,392)), (0,row*392))
        with (OUT/f'contact_{page+1}.png').open('xb') as stream:canvas.save(stream,format='PNG')
    # Remaining five GT pixels are inspected AFTER the RGB-only mask is fixed.
    raw = ROOT/'data/FIVES/train'
    image = cv2.cvtColor(cv2.imread(str(raw/'Original/588_N.png')), cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(image,(512,512),interpolation=cv2.INTER_NEAREST)
    gt = cv2.resize(cv2.imread(str(raw/'Ground truth/588_N.png'),0),(512,512),interpolation=cv2.INTER_NEAREST)
    mask = cv2.imread(str(QC/'images/588_N_FOV.png'),0)>127
    missing = (gt>127)&~mask
    distance = cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    annotated=contour_overlay(rgb,gt)
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(annotated,contours,-1,(255,255,0),1);annotated[missing]=(255,40,40)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(missing.astype(np.uint8),8)
    clusters=[]
    canvas=Image.new('RGB',(512,max(1,count-1)*256),(12,15,22))
    for index in range(1,count):
        x,y,w,h,n=map(int,stats[index]);cx,cy=x+w//2,y+h//2
        left=max(0,min(480,cx-16));top=max(0,min(480,cy-16))
        for column,source in enumerate((rgb,annotated)):
            tile=Image.fromarray(source[top:top+32,left:left+32]).resize((256,256),Image.Resampling.NEAREST)
            canvas.paste(tile,(column*256,(index-1)*256))
        clusters.append(dict(x=x,y=y,width=w,height=h,pixels=n,roi_xywh=[left,top,32,32]))
    with (OUT/'588_N_remaining_GT_tips.png').open('xb') as stream:canvas.save(stream,format='PNG')
    report=dict(source_QC_manifest_sha256=file_sha256(QC/'QC_ONLY.json'),
        screening_pass=sum(r['candidate_trace']['screening_pass'] for r in records),
        unchanged_GT=all(r['mask_before_sha256']==r['mask_after_sha256'] for r in records),
        total_candidate_GT_outside=sum(r['candidate_GT']['outside_FOV'] for r in records),
        remaining_588_N=dict(coordinates_yx=np.argwhere(missing).tolist(),clusters=clusters,
            maximum_distance_px512=float(distance[missing].max()) if missing.any() else 0.,
            original_GT512_sha256=array_hash(gt)),
        training_approved=False,augmentation_applied=False)
    write_json(OUT/'analysis.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
