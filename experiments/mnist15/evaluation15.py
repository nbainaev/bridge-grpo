"""Evaluation-only real-subtype and actual-frozen-output tilt references."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import wasserstein_distance
import core15 as c
from data15 import load_data
from evaluators15 import load_evaluators,load_feature_stats,image_statistics,standardized_features

ROOT=Path(__file__).resolve().parent
def load_task(): return json.loads((ROOT/'task_config.json').read_text())

@torch.no_grad()
def outputs(base,control,pixels,stage,seed,batch=32,verbose=False):
    generator=torch.Generator().manual_seed(seed)
    endpoints=[];costs=[];raw_rms=[]
    for xb in pixels.split(batch):
        noise=torch.randn(len(xb),1,c.K,1024,generator=generator)
        _,u,y=c.rollout(base,control,c.normalize(xb),noise,stage,store=False)
        endpoints.append(c.denormalize(y[:,0]));costs.append(.5*u.square().sum((-1,-2))[:,0])
        raw_rms.append(y[:,0].square().mean(1).sqrt())
        if verbose: print('reference rollout',sum(len(v) for v in endpoints),'/',len(pixels),flush=True)
    return torch.cat(endpoints),torch.cat(costs),torch.cat(raw_rms)

@torch.no_grad()
def make_reference(split='val',n=2048,beta=.02):
    print('preparing reference',split,n,flush=True)
    task=load_task();base=c.load_base();reward,independent=load_evaluators()
    print('loaded frozen models',flush=True)
    x,y,index=load_data(split)
    print('loaded data',len(x),flush=True)
    pool=x[y==task['source_label']]
    rng=torch.Generator().manual_seed(15170 if split=='val' else 15171)
    source=pool[torch.randint(len(pool),(n,),generator=rng)]
    tic=time.perf_counter()
    generated,_,_=outputs(base,None,source,task['stage'],15180 if split=='val' else 15181,verbose=True)
    metrics=batched_statistics(generated,reward,independent,task)
    w=torch.softmax(metrics['reward'].double()/beta,dim=0).float()
    target=x[y==task['target_label']]
    tm=batched_statistics(target,reward,independent,task)
    subset=tm['reward'].bool()
    if not subset.any(): raise RuntimeError('No real target subtype in evaluation split')
    feats=dict(global_features=metrics['features'],global_weights=w,
               real_subtype_features=tm['features'][subset],real_class_features=tm['features'])
    (ROOT/'cache').mkdir(exist_ok=True)
    np.savez_compressed(ROOT/'cache'/f'reference_{split}.npz',**{k:v.numpy() for k,v in feats.items()})
    record=dict(split=split,reference_count=n,successful_generated=int(metrics['reward'].sum()),
                reference_ess=float(1/w.double().square().sum()),beta=beta,
                base_reward=float(metrics['reward'].mean()),base_independent_class=float(metrics['independent_class'].mean()),
                real_class_count=len(target),real_subtype_count=int(subset.sum()),
                seconds=time.perf_counter()-tic,data_access='Evaluation only; never supplied to optimizers',
                caveat='Global tilt is a diagnostic target; fixed-source conditional RL does not guarantee this marginal.')
    (ROOT/'results'/f'reference_{split}.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    return record

@torch.no_grad()
def batched_statistics(images,reward,independent,task,batch=128):
    rows=[image_statistics(x,reward,independent,task['target_label'],task['threshold']) for x in images.split(batch)]
    return {key:torch.cat([row[key] for row in rows]) for key in rows[0]}

def projected_quantiles(features,stats,weights=None,q_count=1024):
    projections=(standardized_features(features,stats)@stats['projections']).numpy()
    quantiles=(np.arange(q_count)+.5)/q_count
    result=np.empty((q_count,projections.shape[1]),dtype=np.float64)
    if weights is None: return np.quantile(projections,quantiles,axis=0)
    weights=np.asarray(weights,dtype=np.float64);weights=weights/weights.sum()
    for j in range(projections.shape[1]):
        order=np.argsort(projections[:,j]);v=projections[order,j];w=weights[order]
        cdf=np.cumsum(w)-.5*w
        result[:,j]=np.interp(quantiles,cdf,v)
    return result

def centroids(images):
    a=images[:,0];den=a.sum((1,2)).clamp_min(1e-6);grid=torch.linspace(0,1,32)
    return torch.stack([(a*grid[None,None,:]).sum((1,2))/den,
                        (a*grid[None,:,None]).sum((1,2))/den],1)

class Evaluator:
    def __init__(self,split='val'):
        self.split=split;self.task=load_task()
        self.reward,self.independent=load_evaluators();self.stats=load_feature_stats()
        x,y,index=load_data(split);mask=y==self.task['source_label']
        self.source=x[mask];self.indices=index[mask]
        reference=np.load(ROOT/'cache'/f'reference_{split}.npz');self.references={}
        for key in ['global','real_subtype','real_class']:
            features=torch.from_numpy(reference[f'{key}_features'])
            weights=reference['global_weights'] if key=='global' else None
            self.references[key]=dict(projections=(standardized_features(features,self.stats)@self.stats['projections']).numpy(),weights=weights)
        self.reference_metadata=json.loads((ROOT/'results'/f'reference_{split}.json').read_text())
    @torch.no_grad()
    def assess(self,base,control,n=128,seed=15200,return_images=False):
        rng=torch.Generator().manual_seed(seed)
        rows=(torch.randperm(len(self.source),generator=rng)[:n] if n<=len(self.source)
              else torch.randint(len(self.source),(n,),generator=rng))
        source=self.source[rows]
        images,kl,rms=outputs(base,control,source,self.task['stage'],seed+100)
        if not torch.isfinite(images).all() or not torch.isfinite(kl).all():
            raise FloatingPointError('Nonfinite endpoint or KL during evaluation')
        values=batched_statistics(images,self.reward,self.independent,self.task)
        projected=(standardized_features(values['features'],self.stats)@self.stats['projections']).numpy()
        result={key:float(v.mean()) for key,v in values.items() if key!='features'}
        result.update(n=n,kl=float(kl.mean()),kl_max=float(kl.max()),raw_endpoint_rms=float(rms.mean()),
             centroid_shift=float((centroids(images)-centroids(source)).norm(dim=1).mean()),
             feature_spread=float(values['features'].std(0,unbiased=False).mean()),
             source_indices_sha256=__import__('hashlib').sha256(self.indices[rows].numpy().tobytes()).hexdigest())
        for key,ref in self.references.items():
            distances=[wasserstein_distance(projected[:,j],ref['projections'][:,j],v_weights=ref['weights'])
                       for j in range(projected.shape[1])]
            result[f'sw1_{key}']=float(np.mean(distances))
        if return_images: return result,source,images
        return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--n',type=int,default=2048)
    a=p.parse_args();torch.set_num_threads(2);print(json.dumps(make_reference(a.split,a.n),indent=2))
