"""Train frozen evaluators on TRAIN and lock leg/attribute on validation only."""
from __future__ import annotations
import argparse,copy,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from data15 import ROOT,VENDOR,load_data,save_split_manifest
from evaluators15 import (RewardCNN,EvalCNN,load_evaluators,load_feature_stats,
    mean_ink,hard_reward,feature_sw1)
sys.path.insert(0,str(VENDOR))
from bridge_cpu import FrozenBridge,normalize,denormalize,load_scaler

def dump(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False))

@torch.no_grad()
def classification(model,x,y,batch=256):
    logits=torch.cat([model(x[i:i+batch]) for i in range(0,len(x),batch)])
    pred=logits.argmax(1)
    per={str(c):float((pred[y==c]==c).float().mean()) for c in range(10)}
    return dict(accuracy=float((pred==y).float().mean()),macro_accuracy=float(np.mean(list(per.values()))),per_class=per)

def fit_evaluators():
    torch.set_num_threads(2);save_split_manifest();(ROOT/'models').mkdir(exist_ok=True)
    xf,yf,_=load_data('fit');xv,yv,_=load_data('val')
    histories={}
    for name,cls,seed in [('reward',RewardCNN,1511),('independent',EvalCNN,1522)]:
        torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+1)
        model=cls();opt=torch.optim.Adam(model.parameters(),lr=.001)
        class_rows=[torch.where(yf==c)[0] for c in range(10)]
        history=[];best=-1;best_state=None;t0=time.perf_counter()
        # Fixed 8-epoch maximum; select by validation macro accuracy only.
        for epoch in range(1,9):
            model.train();sum_loss=0.;correct=0;count=0
            for step in range(math.ceil(len(xf)/256)):
                labels=torch.randint(0,10,(256,),generator=g)
                rows=torch.empty(256,dtype=torch.long)
                for c in range(10):
                    mask=labels==c;n=int(mask.sum());pool=class_rows[c]
                    rows[mask]=pool[torch.randint(len(pool),(n,),generator=g)]
                logits=model(xf[rows]);loss=F.cross_entropy(logits,yf[rows])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                sum_loss+=float(loss.detach())*len(rows);count+=len(rows)
                correct+=int((logits.argmax(1)==yf[rows]).sum())
            model.eval();valid=classification(model,xv,yv)
            row=dict(epoch=epoch,loss=sum_loss/count,train_accuracy=correct/count,validation=valid,
                     elapsed_seconds=time.perf_counter()-t0);history.append(row)
            if valid['macro_accuracy']>best:
                best=valid['macro_accuracy'];best_state=copy.deepcopy(model.state_dict());selected=epoch
            print(json.dumps(dict(classifier=name,**row)),flush=True)
        model.load_state_dict(best_state);model.eval().requires_grad_(False)
        torch.save(dict(state_dict=model.state_dict(),seed=seed,selected_epoch=selected,
                        architecture=cls.__name__,selection='validation macro accuracy; fixed8epochs'),
                   ROOT/'models'/f'eval_{name}.pt')
        histories[name]=dict(seed=seed,selected_epoch=selected,history=history,
            params=sum(p.numel() for p in model.parameters()),validation=classification(model,xv,yv),
            fit_examples=len(xf),val_examples=len(xv))
    reward,independent=load_evaluators()
    with torch.no_grad():
        rng=torch.Generator().manual_seed(1533)
        rows=torch.randperm(len(xf),generator=rng)[:4096]
        feats=torch.cat([independent.features(xf[rows[i:i+256]]) for i in range(0,len(rows),256)])
        dirs=torch.randn(64,96,generator=rng);dirs=dirs/dirs.norm(dim=0,keepdim=True)
        stats=dict(mean=feats.mean(0),std=feats.std(0).clamp_min(.05),projections=dirs,
                   fit_seed=1533,feature_samples=4096,feature_count=64,projection_count=96)
        torch.save(stats,ROOT/'models/eval_feature_stats.pt')
    dump(ROOT/'results/classifiers_validation.json',histories)

@torch.no_grad()
def rollout(bridge,x,stage,mode,seed,batch=32):
    outputs=[];raws=[];g=torch.Generator().manual_seed(seed);h=1/30;s=load_scaler()
    t0=time.perf_counter()
    for i in range(0,len(x),batch):
        z=normalize(x[i:i+batch],s)
        for k in range(30):
            z=z+h*bridge.drift(z,stage+k*h,stage)
            if mode=='standard_em' or k<29:
                std=math.sqrt(10*h) if mode=='standard_em' else math.sqrt(10)*h
                z=z+std*torch.randn(z.shape,generator=g)
        raws.append(z);outputs.append(denormalize(z,s))
    return torch.cat(outputs),torch.cat(raws),time.perf_counter()-t0

@torch.no_grad()
def calibrate():
    torch.set_num_threads(2);bridge=FrozenBridge();reward,independent=load_evaluators();stats=load_feature_stats()
    xv,yv,iv=load_data('val');xf,yf,ifit=load_data('fit')
    gen=torch.Generator().manual_seed(1544);results=[];outputs={}
    for stage,source,target in [(0,1,7),(1,7,9)]:
        available=torch.where(yv==source)[0];rows=available[torch.randperm(len(available),generator=gen)[:256]]
        target_images=xv[yv==target]
        target_feats=torch.cat([independent.features(target_images[i:i+128]) for i in range(0,len(target_images),128)])
        for mode in ['upstream','standard_em']:
            out,raw,secs=rollout(bridge,xv[rows],stage,mode,1555+stage)
            rp=reward(out).softmax(1);ep=independent(out).softmax(1)
            f=independent.features(out)
            scaler=load_scaler();unclipped=(raw-scaler['offset'])/scaler['scale']
            item=dict(stage=stage,source_label=source,target_label=target,sampler=mode,n=len(out),seconds=secs,
                independent_class_accuracy=float((ep.argmax(1)==target).float().mean()),
                reward_class_accuracy=float((rp.argmax(1)==target).float().mean()),
                source_retention=float((ep.argmax(1)==source).float().mean()),
                independent_target_probability=float(ep[:,target].mean()),
                mean_ink=float(mean_ink(out).mean()),mean_raw_norm=float(raw.norm(dim=1).mean()),
                out_of_pixel_range_fraction=float(((unclipped<0)|(unclipped>1)).float().mean()),
                pixel_clipping_mae=float((unclipped-unclipped.clamp(0,1)).abs().mean()),
                finite=bool(torch.isfinite(raw).all()),feature_sw1_to_real_validation=feature_sw1(f,target_feats,stats),
                source_original_indices=iv[rows].tolist(),selection_split='validation from TRAIN')
            results.append(item);outputs[(stage,mode)]=(out,rows)
            print(json.dumps({k:v for k,v in item.items() if k!='source_original_indices'}),flush=True)
    candidates=[r for r in results if r['sampler']=='upstream']
    chosen=sorted(candidates,key=lambda r:(-r['independent_class_accuracy'],r['feature_sw1_to_real_validation']))[0]
    stage=chosen['stage'];source=chosen['source_label'];target=chosen['target_label'];out,rows=outputs[(stage,'upstream')]
    correct=reward(out).argmax(1)==target;correct_fraction=float(correct.float().mean())
    if int(correct.sum())<20: raise RuntimeError('Insufficient class-correct base validation outputs for rare subtype calibration')
    # Aim for 5% global positives in generated calibration, keep threshold fixed.
    quantile=float(np.clip(1-.05/correct_fraction,.5,.98))
    threshold=float(torch.quantile(mean_ink(out[correct]),quantile))
    cfg=dict(study='mnist15',source_label=source,target_label=target,stage=stage,
        attribute='mean_ink',threshold=threshold,reward_class_rule='argmax',reward_value=1.,
        steps=30,eps=10.,noise_mode='upstream',final_step='deterministic and controller disabled',
        calibration_source='MNIST TRAIN validation sources; frozen bridge generated endpoints',
        target_data_for_threshold=False,desired_calibration_success=.05,quantile_among_reward_class_correct=quantile,
        actual_calibration_success=float(hard_reward(out,reward,target,threshold).mean()),
        calibration_n=len(out),leg_selection='upstream independent-classifier accuracy; tie-break featureSW1 to real validation',
        standard_em_policy='diagnostic only; all30steps stochastic; not selected for RL from test',
        prior_scratch_test_peek='Earlier session inspected test and monitored a discarded classifier on test. Fresh classifiers and all current choices use TRAIN fit/validation. Test is not pristine to the researcher; disclose this limitation.')
    dump(ROOT/'task_config.json',cfg)
    # Oracle uses TRAIN-fit true target label AND the exact fixed hard reward.
    target_fit_rows=torch.where(yf==target)[0];fit_reward=[]
    for i in range(0,len(target_fit_rows),128):
        fit_reward.append(hard_reward(xf[target_fit_rows[i:i+128]],reward,target,threshold))
    accepted=target_fit_rows[torch.cat(fit_reward).bool()]
    cfg['oracle_fit_subset_count']=len(accepted)
    dump(ROOT/'task_config.json',cfg)
    dump(ROOT/'configs/oracle_subset.json',dict(split='MNIST TRAIN fit',same_fixed_hard_reward=True,
        fit_rows=accepted.tolist(),original_indices=ifit[accepted].tolist(),n=len(accepted)))
    dump(ROOT/'results/calibration_base.json',dict(rows=results,selected=chosen,task=cfg))
    # Grid is fixed validation examples, unselected by quality.
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(6,12,figsize=(12,6))
    for stage,source,target in [(0,1,7),(1,7,9)]:
        up,rows=outputs[(stage,'upstream')];em,_=outputs[(stage,'standard_em')]
        for r,(images,label) in enumerate([(xv[rows],f'{source} input'),(up,f'{source}→{target} upstream'),(em,f'{source}→{target} EM')]):
            for c in range(12):
                ax=axes[stage*3+r,c];ax.imshow(images[c,0],cmap='gray',vmin=0,vmax=1);ax.set_xticks([]);ax.set_yticks([])
                if c==0:ax.set_ylabel(label,fontsize=8)
    fig.suptitle('Fixed validation examples: pretrained checkpoint; no base retraining')
    fig.tight_layout();fig.savefig(ROOT/'base_quality.png',dpi=180);plt.close(fig)
    print('TASK_LOCKED',json.dumps(cfg),flush=True)
    # Independent sampling/noise from the same validation pool; source rows may overlap calibration.
    available=torch.where(yv==cfg['source_label'])[0]
    g=torch.Generator().manual_seed(1566);group_rows=available[torch.randperm(len(available),generator=g)[:64]]
    grouped=xv[group_rows].repeat_interleave(8,dim=0)
    group_out,_,secs=rollout(bridge,grouped,cfg['stage'],'upstream',1577)
    group_reward=hard_reward(group_out,reward,cfg['target_label'],threshold).view(64,8)
    counts=group_reward.sum(1)
    diversity=dict(split='validation only',groups=64,group_size=8,paths=512,seconds=secs,
        success_fraction=float(group_reward.mean()),mixed_reward_group_fraction=float(((counts>0)&(counts<8)).float().mean()),
        all_fail_fraction=float((counts==0).float().mean()),all_success_fraction=float((counts==8).float().mean()),
        success_count_histogram=torch.bincount(counts.long(),minlength=9).tolist(),
        source_original_indices=iv[group_rows].tolist(),
        source_overlap_with_threshold_calibration=int(torch.isin(group_rows,outputs[(cfg['stage'],'upstream')][1]).sum()),
        note='Fresh rollout noise and independent input selection, not a fully disjoint source subset.')
    dump(ROOT/'results/calibration_group_diversity.json',diversity);print('GROUPS',json.dumps(diversity),flush=True)

@torch.no_grad()
def test_classifiers():
    assert (ROOT/'task_config.json').exists(),'Task must be locked before any current test evaluation'
    torch.set_num_threads(2);r,e=load_evaluators();x,y,_=load_data('test')
    obj=dict(reward=classification(r,x,y),independent=classification(e,x,y),
        role='evaluation only, after task lock; no checkpoint or threshold changes')
    dump(ROOT/'results/classifiers_test.json',obj);print('TEST_EVALUATORS',json.dumps(obj),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['classifiers','calibrate','test_classifiers','all'],default='all');args=p.parse_args()
    (ROOT/'results').mkdir(exist_ok=True);(ROOT/'configs').mkdir(exist_ok=True)
    if args.phase in ('classifiers','all'):fit_evaluators()
    if args.phase in ('calibrate','all'):calibrate()
    if args.phase in ('test_classifiers','all'):test_classifiers()
