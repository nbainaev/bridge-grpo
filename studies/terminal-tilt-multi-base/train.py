"""DPOK Eq9, Flow-GRPO Eq4-5, RAM Appendix C6, and labelled research variants."""
import argparse,json,math,time,traceback
from dataclasses import dataclass,asdict
from pathlib import Path
import numpy as np
import torch
import core as c

@dataclass
class Config:
    method:str='grpo'
    base_id:str='legacy'
    seed:int=101
    lr:float=0.001
    epochs:int=4
    batches:int=150
    groups:int=12
    group_size:int=8
    corrector_every:int=25
    corrector_samples:int=1024
    eval_every:int=10
    eval_samples:int=1024
    final_samples:int=8192
    beta:float=1.0
    kl_scale:float=1.0
    clip:float=0.2
    steepness:float=5.0
    ea_amplitude:float=3.0
    ea_bonus:float=5.0
    ea_start:int=25
    ea_end:int=50
    split:str='test'
    label:str=''
    save_model:bool=True

def prepare_context(base,base_id='legacy'):
    path=c.root_for(base_id)/'models/context.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): return json.loads(path.read_text())
    p,_,_=c.sample_paths(base,None,8192,6001)
    center=p[:,-1].mean(0);scale=p[:,-1].std(0)
    potential=c.Potential(center,scale)
    fp,_,_=c.sample_paths(base,None,4096,6002)
    h0,mse=potential.fit_pairs(fp[:,0],fp[:,-1])
    out=dict(center=center.tolist(),scale=scale.tolist(),ridge=potential.ridge,
             h0=h0.tolist(),initial_fit_mse=mse,basis_dim=potential.dim,
             calibration_paths=8192,initial_fit_paths=4096,calibration_seed=6001,fit_seed=6002,
             data_access='Frozen-model generated endpoint pairs only.')
    path.write_text(json.dumps(out,indent=2));return out

def ea_weight(cfg,step):
    if cfg.method=='ea_grpo': return 1.0
    if cfg.method!='ea_anneal' or step>cfg.ea_end: return 0.0
    if step<=cfg.ea_start: return 1.0
    return max(0.0,(cfg.ea_end-step)/max(1,cfg.ea_end-cfg.ea_start))

def train(cfg,evaluator):
    assert cfg.method in ['dpok','flow_grpo','ram_local','grpo','ea_grpo','ea_anneal','am','nocorr']
    assert cfg.method!='dpok' or cfg.epochs==1
    assert cfg.group_size==8 and cfg.beta==1
    torch.set_num_threads(1);torch.manual_seed(cfg.seed)
    base=c.load_base(cfg.base_id);ctrl=c.Net(64,zero=True)
    opt=torch.optim.Adam(ctrl.parameters(),lr=cfg.lr)
    ctx=json.loads((c.root_for(cfg.base_id)/'models/context.json').read_text())
    potential=c.Potential(ctx['center'],ctx['scale'],ctx['ridge'])
    h0=torch.tensor(ctx['h0']);h=h0.clone()
    rng=c.generator(cfg.seed+100000);extra_rng=c.generator(cfg.seed+200000)
    b,g=cfg.groups,cfg.group_size
    times=(torch.arange(c.N)*c.DT).repeat(b*g).reshape(-1,1)
    train_seconds=0.;eval_seconds=0.;corr_transitions=0;updates=0
    logs=[];trace=[];correction=[]
    def evaluate(step,final=False):
        nonlocal eval_seconds
        tic=time.perf_counter()
        seed=8202 if cfg.split=='test' else 7202
        if final: seed+=1
        row=evaluator.assess(base,ctrl,seed,potential=potential,coeff=h,delta=h0-h,
                            n=cfg.final_samples if final else cfg.eval_samples)
        row.update(batch=step,queries=step*b*g,controller_transitions=step*b*g*c.N,
                   corrector_transitions=corr_transitions,
                   total_transitions=step*b*g*c.N+corr_transitions,
                   optimizer_updates=updates,training_seconds=train_seconds)
        eval_seconds+=time.perf_counter()-tic
        return row
    trace.append(evaluate(0))
    for step in range(1,cfg.batches+1):
        tic=time.perf_counter()
        x,_=c.source(b,rng);eps=torch.randn(b,g,c.N,2,generator=rng)
        fail=torch.zeros(b,dtype=torch.bool);good=torch.zeros(b,4,dtype=torch.bool)
        eps_ratio=eps
        weight=ea_weight(cfg,step)
        use_ea=weight>0
        if use_ea:
            p0,u0=c.rollout(base,ctrl,x,eps[:,:4])
            r0=c.hard_reward(p0[:,:,-1]);fail=(r0<0).all(1)
            direction=torch.randn(b,4,1,2,generator=extra_rng)
            direction=direction/direction.norm(dim=-1,keepdim=True).clamp_min(1e-8)
            env=torch.sin(math.pi*(torch.arange(c.N)+0.5)/c.N)[None,None,:,None]
            shift=weight*cfg.ea_amplitude*direction*env*fail[:,None,None,None]
            p1,u1=c.rollout(base,ctrl,x,eps[:,4:],shift=shift)
            paths=torch.cat((p0,p1),1);old=torch.cat((u0,u1),1)
            r1=c.hard_reward(p1[:,:,-1]);good=(r1==0)&fail[:,None]
            # Deliberately biased off-policy surrogate: no behavior IS weight.
            eps_ratio=torch.cat((eps[:,:4],eps[:,4:]+math.sqrt(c.DT)*shift),1)
        else: paths,old=c.rollout(base,ctrl,x,eps)
        y=paths[:,:,-1].reshape(-1,2)
        with torch.no_grad():
            raw=torch.cat((r0,r1),1) if use_ea else c.hard_reward(y).reshape(b,g)
            cv=(potential.features(y)@(h0-h)).reshape(b,g)
            effective=raw+cfg.beta*cv
            cost=0.5*c.DT*old.square().sum(-1)
            value=effective[:,:,None]-cfg.beta*c.future_sum(cost)
            if cfg.method=='flow_grpo':
                std=effective.std(dim=1,keepdim=True,unbiased=False)
                advantage=((effective-effective.mean(1,keepdim=True))/(std+1e-4))[:,:,None].expand(b,g,c.N)
            elif cfg.method=='dpok': advantage=c.loo(effective)[:,:,None].expand(b,g,c.N)
            elif use_ea:
                advantage=torch.empty_like(value)
                advantage[:,:4]=c.loo(value[:,:4])
                advantage[:,4:]=value[:,4:]-value[:,:4].mean(1,keepdim=True)
                advantage[:,4:]+=weight*cfg.ea_bonus*good[:,:,None]
            else: advantage=c.loo(value)
        z=paths[:,:,:-1].reshape(-1,2);old_flat=old.reshape(-1,2)
        noise=eps_ratio.reshape(-1,2);adv=advantage.reshape(-1).detach();target=None
        if cfg.method=='ram_local':
            target=c.ram_local_target(base,z,times,eps.reshape(-1,2),adv,cfg.beta)
        elif cfg.method=='am':
            target=c.adjoint_target(base,paths.reshape(-1,c.N+1,2),potential,h0-h,
                                    cfg.steepness,cfg.beta).reshape(-1,2)
        norms=[];clips=[]
        for epoch in range(cfg.epochs):
            new=ctrl(z,times)
            if target is not None: loss=0.5*(new-target).square().sum(-1).mean()
            elif cfg.method=='dpok':
                shift=math.sqrt(c.DT)*(new-old_flat)
                logp=-0.5*(noise-shift).square().sum(-1)
                loss=(-logp*adv+cfg.beta*0.5*c.DT*new.square().sum(-1)).mean()
            else:
                shift=math.sqrt(c.DT)*(new-old_flat)
                ratio=((noise*shift).sum(-1)-0.5*shift.square().sum(-1)).clamp(-20,20).exp()
                clipped=ratio.clamp(1-cfg.clip,1+cfg.clip)
                loss=(-torch.minimum(ratio*adv,clipped*adv)+cfg.beta*cfg.kl_scale*0.5*c.DT*new.square().sum(-1)).mean()
                clips.append(float(((ratio<1-cfg.clip)|(ratio>1+cfg.clip)).float().mean().detach()))
            if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss {cfg.method} {cfg.seed} {step}')
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(ctrl.parameters(),1.0)
            opt.step();updates+=1;norms.append(float(norm))
        logs.append(dict(batch=step,mean_reward=float(raw.mean()),
                         ea_weight=weight,ea_sampling_branch=use_ea,
                         exploration_drift_amplitude=weight*cfg.ea_amplitude,
                         exploration_bonus=weight*cfg.ea_bonus,
                         all_fail_group_fraction=float((raw<0).all(1).float().mean()),
                         advantage_sd=float(adv.std()),gradient_norm=float(np.mean(norms)),
                         ppo_clip_fraction=float(np.mean(clips)) if clips else None,
                         exploration_trigger_fraction=float(fail.float().mean()),
                         exploration_success_fraction=float(good.float().mean()),terminal_correction_std=float(cv.std())))
        if step%cfg.corrector_every==0:
            cp,_,_=c.sample_paths(base,ctrl,cfg.corrector_samples,90000+cfg.seed*100+step)
            fitted,mse=potential.fit_pairs(cp[:,0],cp[:,-1])
            if cfg.method!='nocorr': h=fitted
            corr_transitions+=cfg.corrector_samples*c.N
            correction.append(dict(batch=step,training_score_mse=mse,coeff_norm=float(h.norm()),
                                   potential_delta_norm=float((h0-h).norm())))
        train_seconds+=time.perf_counter()-tic
        if step%cfg.eval_every==0 or step==cfg.batches: trace.append(evaluate(step))
    final=evaluate(cfg.batches,final=True)
    q=np.array([v['queries'] for v in trace],dtype=float)
    tr=np.array([v['total_transitions'] for v in trace],dtype=float)
    sw=np.array([v['sw1'] for v in trace])
    result=dict(config=asdict(cfg),trace=trace,final=final,
                auc_sw1_queries=float(np.trapezoid(sw,q)/q[-1]),
                auc_sw1_transitions=float(np.trapezoid(sw,tr)/tr[-1]),
                training_seconds=train_seconds,evaluation_seconds=eval_seconds,
                query_count=cfg.batches*b*g,controller_transitions=cfg.batches*b*g*c.N,
                corrector_transitions=corr_transitions,optimizer_updates=updates,
                batch_diagnostics=logs,corrector_diagnostics=correction,
                scope='Independent base ids are outer experimental units; controller seeds are nested.',
                beta_caveat='Group-standardized Flow-GRPO has a changing effective raw-reward temperature.')
    return result,ctrl,h

def run_one(config_path,output_path):
    from evaluation import Evaluator
    cfg=Config(**json.loads(Path(config_path).read_text()));output=Path(output_path)
    if output.exists():
        existing=json.loads(output.read_text())
        if existing.get('config')!=asdict(cfg):
            raise ValueError(f'Existing result has a different config: {output}')
        if cfg.save_model and existing.get('status')!='failed' and not output.with_suffix('.pt').exists():
            raise ValueError(f'Existing result is missing its trained model: {output}')
        return existing
    evaluator=Evaluator(cfg.split,n_eval=cfg.eval_samples,base_id=cfg.base_id)
    try:
        result,ctrl,h=train(cfg,evaluator)
    except (RuntimeError,ValueError) as error:
        numerical=any(token in str(error).lower() for token in
            ['nonfinite','non-finite','expected finite','singular','ill-conditioned'])
        if not numerical: raise
        frame=error.__traceback__;state={}
        while frame is not None:
            if frame.tb_frame.f_code.co_name=='train': state=frame.tb_frame.f_locals
            frame=frame.tb_next
        step=int(state.get('step',0))
        def finite_json(v):
            if isinstance(v,float) and not math.isfinite(v): return None
            if isinstance(v,list): return [finite_json(x) for x in v]
            if isinstance(v,dict): return {k:finite_json(x) for k,x in v.items()}
            return v
        result=finite_json(dict(status='failed',config=asdict(cfg),
            failure=dict(type=type(error).__name__,message=str(error),batch=step,
                         queries=step*cfg.groups*cfg.group_size,
                         optimizer_updates=int(state.get('updates',0)),
                         corrector_transitions=int(state.get('corr_transitions',0))),
            trace=state.get('trace',[]),batch_diagnostics=state.get('logs',[]),
            note='Numerical training failure, retained; never silently excluded from reporting.'))
        output.parent.mkdir(parents=True,exist_ok=True)
        tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(output)
        print(json.dumps(dict(failed=output.name,**result['failure'])),flush=True)
        return result
    output.parent.mkdir(parents=True,exist_ok=True)
    # Diagnostics can overflow while the actual loss, parameters and endpoint
    # metrics stay finite (e.g. float32 norm accumulation in gradient clipping).
    # An infinite clipping norm can affect the update; keep it as a numerical
    # stability warning rather than calling it a harmless logging-only event.
    # Preserve this event explicitly rather than losing the completed run to a
    # JSON serialization failure. Never replace a nonfinite scientific metric.
    warnings=[]
    for row in result['batch_diagnostics']:
        for key,value in list(row.items()):
            if isinstance(value,float) and not math.isfinite(value):
                warnings.append(dict(batch=row['batch'],field=key,value=repr(value)))
                row[key]=None
    result['nonfinite_diagnostic_warnings']=warnings
    tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(output)
    if cfg.save_model:
        torch.save(dict(control=ctrl.state_dict(),corrector=h,config=asdict(cfg)),output.with_suffix('.pt'))
    print(json.dumps(dict(done=output.name,method=cfg.method,seed=cfg.seed,auc=result['auc_sw1_queries'],
                         final_sw1=result['final']['sw1'],seconds=result['training_seconds'])),flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config');parser.add_argument('--output')
    parser.add_argument('--context',action='store_true');parser.add_argument('--base-id',default='legacy')
    args=parser.parse_args();torch.set_num_threads(1)
    if args.context: print(json.dumps(prepare_context(c.load_base(args.base_id),args.base_id),indent=2))
    else: run_one(args.config,args.output)
