"""Fit-only immutable mask reads and separate cross-section metadata."""
from pathlib import Path
import sys,json,csv,hashlib,time,collections
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"benchmark"))
import numpy as np,cv2
from scipy import ndimage as ndi
from research.branch_interval_v1.cache import PathCache,sha,read
from research.quality_conditioning_v1.prototype_v1.metadata import load_frozen_contract
HERE=Path(__file__).resolve().parent
DEST=ROOT/"artifacts/cross_section_preflight_v1_2026-12-02"
OLD_CACHE=ROOT/"artifacts/branch_interval_preparation_v1_2026-11-27/path_cache"
AXES=np.array([[1,0],[0,1],[1,1],[1,-1]],dtype=np.int64)
UNIT=AXES/np.linalg.norm(AXES,axis=1)[:,None]

def transform_coords(c,height,width,code):
    a=np.array(c,dtype=np.int64,copy=True)
    if code&1:a[...,1]=width-1-a[...,1]
    if code&2:a[...,0]=height-1-a[...,0]
    hh,ww=height,width
    for _ in range(code//4):
        a=np.stack((ww-1-a[...,1],a[...,0]),axis=-1);hh,ww=ww,hh
    return a

def transformed_mask(mask,code):
    a=mask
    if code&1:a=np.fliplr(a)
    if code&2:a=np.flipud(a)
    return np.rot90(a,code//4)

def extract(mask,paths):
    radius=ndi.distance_transform_edt(mask)
    skeleton=np.zeros(mask.shape,bool)
    allcoords=[];alllabels=[];branches=[];axisids=[]
    counters=collections.Counter();coveredbranches=0
    h,w=mask.shape
    for branch,(path,cycle) in enumerate(paths):
        skeleton[path[:,0],path[:,1]]=1
        length=len(path)
        counters["all_branch_points"]+=length
        if length<9:
            counters["short_branch_points"]+=length
            continue
        positions=np.arange(length) if cycle else np.arange(4,length-4)
        centers=path[positions]
        thin=radius[centers[:,0],centers[:,1]]<=1.5
        positions=positions[thin];centers=centers[thin]
        counters["thin_interior_candidates"]+=len(centers)
        if not len(centers):continue
        windows=path[(positions[:,None]+np.arange(-3,4)[None,:])%length].astype(np.float64)
        windows-=windows.mean(1,keepdims=True)
        cov=np.einsum("nki,nkj->nij",windows,windows)/7
        eig,vec=np.linalg.eigh(cov)
        stable=eig[:,1]>=1.1*np.maximum(eig[:,0],1e-12)
        tangent=vec[:,:,1];normal=np.stack((-tangent[:,1],tangent[:,0]),axis=1)
        chosen=np.abs(normal@UNIT.T).argmax(1)
        coords=centers[:,None,:]+np.arange(-4,5)[None,:,None]*AXES[chosen][:,None,:]
        valid=stable&(coords[:,:,0]>=0).all(1)&(coords[:,:,0]<h).all(1)&(coords[:,:,1]>=0).all(1)&(coords[:,:,1]<w).all(1)
        counters["unstable_or_outside"]+=int((~valid).sum())
        coords=coords[valid];chosen=chosen[valid]
        if not len(coords):continue
        labels=mask[coords[:,:,0],coords[:,:,1]]
        components=((~labels[:,:-1])&labels[:,1:]).sum(1)+labels[:,0]
        valid=(~labels[:,0])&(~labels[:,-1])&labels[:,4]&(components==1)
        counters["nonisolated_or_no_background_ends"]+=int((~valid).sum())
        coords=coords[valid];labels=labels[valid];chosen=chosen[valid]
        if len(coords):
            coveredbranches+=1;allcoords.append(coords);alllabels.append(labels)
            branches.append(np.full(len(coords),branch,np.int32));axisids.append(chosen)
    coords=np.concatenate(allcoords).astype(np.uint16) if allcoords else np.empty((0,9,2),np.uint16)
    labels=np.concatenate(alllabels).astype(np.uint8) if alllabels else np.empty((0,9),np.uint8)
    branch=np.concatenate(branches) if branches else np.empty(0,np.int32)
    axis=np.concatenate(axisids).astype(np.uint8) if axisids else np.empty(0,np.uint8)
    thin_total=int((skeleton&(radius<=1.5)).sum())
    counters.update(sections=len(coords),thin_branch_points=thin_total,all_branches=len(paths),covered_branches=coveredbranches)
    return dict(coords=coords,labels=labels,branch=branch,axis=axis),dict(counters)

def build():
    cv2.setNumThreads(1);start=time.monotonic()
    DEST.mkdir(exist_ok=True)
    if (DEST/"sections.npz").exists():raise RuntimeError("Refusing cache overwrite")
    contract=load_frozen_contract(ROOT);cache=PathCache(OLD_CACHE)
    expected={r["file"]:r["GT_sha256"] for r in cache.manifest["records"]}
    with (ROOT/"data/quality.csv").open(encoding="utf-8-sig",newline="") as f:
        quality={r["file"]:r for r in csv.DictReader(f) if r["split"]=="train"}
    allcoords=[];alllabels=[];allbranches=[];allaxis=[];offset=[0];records=[];protected={}
    d4=0
    for ix,name in enumerate(contract.fit_names):
        p=ROOT/"data/FIVES/train/Ground truth"/name;b=p.read_bytes();digest=hashlib.sha256(b).hexdigest()
        if digest!=expected[name]:raise RuntimeError("Frozen mask hash differs:"+name)
        protected[str(p)]=digest
        raw=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_GRAYSCALE)
        if raw is None:raise ValueError("Cannot decode mask")
        mask=cv2.resize(raw,(512,512),interpolation=cv2.INTER_NEAREST)>127
        item,counts=extract(mask,cache.get(name))
        for code in range(16):
            c=transform_coords(item["coords"],512,512,code);m=transformed_mask(mask,code)
            if not np.array_equal(m[c[:,:,0],c[:,:,1]],item["labels"]):raise RuntimeError("D4 label mismatch")
            d4+=1
        allcoords.append(item["coords"]);alllabels.append(item["labels"]);allbranches.append(item["branch"]);allaxis.append(item["axis"])
        offset.append(offset[-1]+len(item["branch"]))
        qr=quality[name]
        records.append(dict(file=name,disease=qr["disease"],any_bad=int(qr["any_bad"]),
          coverage=counts["sections"]/max(1,counts["thin_branch_points"]),**counts))
        if (ix+1)%120==0:print(json.dumps({"fit_masks_processed":ix+1,"elapsed_seconds":round(time.monotonic()-start,1)}),flush=True)
    for p,digest in protected.items():
        if sha(p)!=digest:raise RuntimeError("Protected GT changed")
    with (DEST/"sections.npz").open("xb") as f:
        np.savez_compressed(f,names=np.array(contract.fit_names),coords=np.concatenate(allcoords),labels=np.concatenate(alllabels),
          branch=np.concatenate(allbranches),axis=np.concatenate(allaxis),image_offsets=np.array(offset,np.int64))
    groups={}
    for key in ("all","bad","good","A","D","G","N"):
        rr=[r for r in records if key=="all" or (key in ("bad","good") and r["any_bad"]==int(key=="bad")) or r["disease"]==key]
        if not rr:continue
        axiscounts=np.zeros(4,np.int64)
        for r in rr:
            j=contract.fit_names.index(r["file"])
            axiscounts+=np.bincount(allaxis[j],minlength=4)
        groups[key]=dict(images=len(rr),images_without_sections=sum(r["sections"]==0 for r in rr),
          sections=sum(r["sections"] for r in rr),thin_branch_points=sum(r["thin_branch_points"] for r in rr),
          pooled_coverage=sum(r["sections"] for r in rr)/max(1,sum(r["thin_branch_points"] for r in rr)),
          median_image_coverage=float(np.median([r["coverage"] for r in rr])),axis_counts=axiscounts.tolist())
    result=dict(status="COMPLETE",fit_images=480,validation_pixels_decoded=0,official_test_opened=0,training_epochs=0,optimizer_steps=0,
       cache_sha256=sha(DEST/"sections.npz"),d4_image_code_checks=d4,groups=groups,records=records,
       protected_GT_files=protected,existing_path_cache_sha256=sha(OLD_CACHE/"paths.npz"),
       source_files={str(p):sha(p) for p in HERE.glob("*.py")},elapsed_seconds=time.monotonic()-start)
    with (DEST/"GEOMETRY_CHECKS.json").open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print(json.dumps({k:result[k] for k in ("status","fit_images","d4_image_code_checks","groups","elapsed_seconds")}),flush=True)

class SectionCache:
    def __init__(self):
        self.manifest=read(DEST/"GEOMETRY_CHECKS.json");self.data=None
        if sha(DEST/"sections.npz")!=self.manifest["cache_sha256"]:raise RuntimeError("Cache hash changed")
    def _load(self):
        if self.data is None:
            with np.load(DEST/"sections.npz",allow_pickle=False) as z:self.data={k:z[k] for k in z.files}
            self.index={str(n):i for i,n in enumerate(self.data["names"])}
    def get(self,name):
        self._load();i=self.index[name];a,b=self.data["image_offsets"][i:i+2]
        return {k:self.data[k][a:b] for k in ("coords","labels","branch")}

if __name__=="__main__":build()
