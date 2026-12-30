"""Explicit factorial sampling. No data reads, global RNG use or training here."""
import base64
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Sampler, SubsetRandomSampler, WeightedRandomSampler

VERSION='E_factorial_sampling_v1'
POLICIES=('legacy_subset_without_replacement','disease_normalized_quality3_replacement')


def require(ok,message):
    if not ok:raise ValueError(message)


def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def quality_metadata(path,expected_sha,names,fit_indices):
    require(sha_file(path)==expected_sha,'Pinned quality CSV changed')
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        rows=[r for r in csv.DictReader(stream) if r['split']=='train']
    mapping={r['file']:r for r in rows}
    require(len(mapping)==len(rows)==len(names) and set(mapping)==set(names),'Train quality coverage/duplicates differ')
    for name,row in mapping.items():
        require(row['disease'] in ('A','D','G','N') and Path(name).stem.rsplit('_',1)[-1]==row['disease'],
                'Disease label/filename mismatch')
        require(all(row[k] in ('0','1') for k in ('IC','Blur','LC','any_bad')),'Invalid binary quality label')
        score=sum(int(row[k]) for k in ('IC','Blur','LC'))
        require(int(row['score'])==score and int(row['any_bad'])==int(score<3),'Quality score/any_bad inconsistent')
    require(len(fit_indices)==len(set(fit_indices)) and all(0<=i<len(names) for i in fit_indices),'Invalid fit indices')
    fit={int(i):dict(file=names[i],disease=mapping[names[i]]['disease'],any_bad=int(mapping[names[i]]['any_bad']))
         for i in fit_indices}
    weights=torch.zeros(len(names),dtype=torch.double)
    counts={d:Counter(r['any_bad'] for r in fit.values() if r['disease']==d) for d in ('A','D','G','N')}
    for i,row in fit.items():
        group=counts[row['disease']];n=sum(group.values())
        weights[i]=n/(group[0]+3*group[1])*(3 if row['any_bad'] else 1)
    require(abs(weights.sum().item()-len(fit_indices))<1e-9,'Disease-normalized mass differs')
    descriptor=dict(version=VERSION,quality_csv_sha256=expected_sha,
        weights_sha256=hashlib.sha256(weights.numpy().tobytes()).hexdigest(),
        disease_counts={d:dict(good=counts[d][0],bad=counts[d][1]) for d in counts},
        expected_disease_draws={d:sum(counts[d].values()) for d in counts},
        expected_bad_draws=sum(weights[i].item() for i,r in fit.items() if r['any_bad']),
        fit_count=len(fit_indices),replacement=True,
        limitation='Quality weighting and replacement jointly define S; group shares preserved in expectation only.')
    return fit,weights,descriptor


def effective_policy(fit_indices,metadata,weights,descriptor,policy):
    require(policy in POLICIES,'Unknown explicit sampling policy')
    effective=weights.clone()
    if policy==POLICIES[0]:
        effective.zero_();effective[fit_indices]=1.
    result=dict(descriptor,policy=policy,replacement=policy==POLICIES[1],
        weights_sha256=hashlib.sha256(effective.numpy().tobytes()).hexdigest(),
        expected_bad_draws=sum(effective[i].item() for i,r in metadata.items() if r['any_bad']))
    return effective,result


class EpochDrawSampler(Sampler):
    """Wrap exact legacy PyTorch samplers and attach epoch/draw identifiers."""
    def __init__(self,fit_indices,weights,metadata,policy,seed,next_epoch=1):
        require(policy in POLICIES and type(seed) is int and type(next_epoch) is int and next_epoch>=1,
                'Explicit sampling policy/seed/epoch required')
        self.policy,self.metadata,self.next_epoch=policy,metadata,next_epoch
        gen=torch.Generator().manual_seed(seed+1)
        self.base=(WeightedRandomSampler(weights,num_samples=len(fit_indices),replacement=True,generator=gen)
                   if policy==POLICIES[1] else SubsetRandomSampler(fit_indices,generator=gen))
        self.current_plan=None

    @property
    def generator(self):return self.base.generator

    def __len__(self):return len(self.base)

    def __iter__(self):
        epoch=self.next_epoch
        before=base64.b64encode(self.generator.get_state().numpy().tobytes()).decode()
        indices=[int(i) for i in self.base]
        require(len(indices)==len(self) and all(i in self.metadata for i in indices),'Sampler reached non-fit image')
        self.current_plan=dict(epoch=epoch,indices=indices,policy=self.policy,
            generator_before_base64=before,
            generator_after_base64=base64.b64encode(self.generator.get_state().numpy().tobytes()).decode())
        for position,index in enumerate(indices):yield index,epoch,position
        self.next_epoch=epoch+1


def photo_seed(model_seed,epoch,position,file):
    return int.from_bytes(hashlib.sha256(f'E_photo_rng_v1|{model_seed}|{epoch}|{position}|{file}'.encode()).digest()[:8],'little')


def plan_summary(plan,metadata,records,weights_sha):
    indices=plan['indices']
    require([r['index'] for r in records]==indices and
            [r['position'] for r in records]==list(range(len(indices))) and
            all(r['epoch']==plan['epoch'] for r in records),'Delivered batches differ from planned draw order')
    repeats=Counter(indices);cells={d:{'good':0,'bad':0} for d in ('A','D','G','N')};ops=Counter()
    for i,r in zip(indices,records):
        member=metadata[i];cells[member['disease']]['bad' if member['any_bad'] else 'good']+=1
        require(r['file']==member['file'],'Delivered metadata filename differs')
        ops.update(r.get('photometry',{}).get('legacy_arithmetic_trace',{}).get('applied_order',[]))
    return dict(epoch=plan['epoch'],policy=plan['policy'],draws=len(indices),unique_images=len(repeats),
        repeated_draws=len(indices)-len(repeats),draw_order_sha256=json_sha([metadata[i]['file'] for i in indices]),
        weights_sha256=weights_sha,disease_quality_json=json.dumps(cells,sort_keys=True),
        repeat_histogram_json=json.dumps(dict(Counter(repeats.values())),sort_keys=True),
        photometry_operations_json=json.dumps(dict(ops),sort_keys=True),
        geometry_sha256=json_sha([r['geometry'] for r in records]))
