"""Integer per-image counts; stable unrounded float64 aggregation, independent of grouping."""
import math,json,hashlib

def image_metrics(name,tp,fp,fn,bad):
    tp,fp,fn=int(tp),int(fp),int(fn)
    if min(tp,fp,fn)<0:raise ValueError('Negative pixel count')
    den=2*tp+fp+fn
    return dict(file=str(name),tp=tp,fp=fp,fn=fn,bad=bool(bad),
        dice=2*tp/den if den else 1.,precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.)

def summarize(images):
    ordered=sorted(images,key=lambda r:r['file'])
    if not ordered or len({r['file'] for r in ordered})!=len(ordered):raise ValueError('Missing/duplicate validation image')
    avg=lambda rr,k:math.fsum(r[k] for r in rr)/len(rr)
    result={'macro_dice':avg(ordered,'dice'),'macro_precision':avg(ordered,'precision'),'macro_recall':avg(ordered,'recall')}
    for name,bad in [('bad',True),('good',False)]:
        selected=[r for r in ordered if r['bad']==bad]
        if selected:
            result[name+'_macro_dice']=avg(selected,'dice')
            result[name+'_macro_precision']=avg(selected,'precision')
            result[name+'_macro_recall']=avg(selected,'recall')
    result['validation_per_image_json']=json.dumps(ordered,separators=(',',':'),allow_nan=False)
    return result

def order_hash(names):return hashlib.sha256(json.dumps(names,separators=(',',':')).encode()).hexdigest()
