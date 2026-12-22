"""Matched-budget CPU pilot on a frozen discrete MNIST SB-Flow checkpoint."""
from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
import hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
import core15 as c
from data15 import load_data
from evaluation15 import Evaluator, load_task
from evaluators15 import hard_reward, load_evaluators
from oracle15 import GTBridgeMatching, select_oracle_subset

ROOT=Path(__file__).resolve().parent
RUNNER_CODE_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
METHODS={'dpok','flow_grpo','ram_local','grpo','ea_grpo','ea_anneal','am','gt_matching'}

@dataclass
class Config:
    method: str
    seed: int
    lr: float=.001
    batches: int=60
    groups: int=4
    group_size: int=8
    beta: float=.02
    time_samples: int=8
    epochs: int=1
    eval_every: int=20
    eval_samples: int=128
    final_samples: int=384
    split: str='test'
    ea_amplitude: float=6.0
    ea_bonus: float=1.0
    ea_start: int=10
    ea_end: int=20
    threads: int=2
    clip: float=.2
    grad_clip: float=1.0
    controller_width: int=12
    eval_seed: int=15200
    save_checkpoints: bool=True

def canonical_config(config):
    cfg=Config(**config)
    if cfg.method not in METHODS: raise ValueError(cfg.method)
    if cfg.epochs!=1: raise ValueError('This pilot has exactly one optimizer update per batch')
    if cfg.group_size!=8 or cfg.groups<1: raise ValueError('This pilot uses groups of eight')
    if not (1<=cfg.time_samples<=c.K) or cfg.beta<=0 or cfg.batches<1: raise ValueError('Invalid budget')
    if cfg.ea_start<0 or cfg.ea_end<=cfg.ea_start: raise ValueError('Invalid EA schedule')
    if cfg.split not in ('val','test'): raise ValueError('Invalid evaluation split')
    return asdict(cfg)

def finite_tree(value,prefix='result'):
    if isinstance(value,dict):
        for key,child in value.items(): finite_tree(child,prefix+'.'+str(key))
    elif isinstance(value,(list,tuple)):
        for i,child in enumerate(value): finite_tree(child,prefix+'.'+str(i))
    elif isinstance(value,(float,np.floating)) and not math.isfinite(float(value)):
        raise FloatingPointError('Nonfinite '+prefix)

def atomic_json(path,record):
    finite_tree(record);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(record,indent=2,allow_nan=False));temporary.replace(path)

def normalized_aucs(trace,axis):
    if len(trace)<2: return None
    x=np.asarray([row[axis] for row in trace],dtype=float);span=x[-1]-x[0]
    if not span>0: return None
    metrics=('reward','independent_success','reward_class','independent_class','attribute',
             'ink','sw1_global','sw1_real_subtype','sw1_real_class','kl')
    return {key:float(np.trapezoid([row['metrics'][key] for row in trace],x)/span) for key in metrics}

def train(config,output):
    config=canonical_config(config);cfg=Config(**config)
    torch.set_num_threads(cfg.threads);task=load_task()
    task_hash=hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest()
    if output.exists():
        saved=json.loads(output.read_text())
        if saved.get('config')!=config or saved.get('task_config_sha256')!=task_hash:
            raise ValueError('Existing run differs from requested config or task: '+str(output))
        if saved.get('status')=='completed' and not output.with_suffix('.pt').is_file():
            raise ValueError('Completed JSON is missing its checkpoint')
        if saved.get('status') not in ('completed','failed'): raise ValueError('Invalid saved status')
        return saved
    started=time.perf_counter();base=c.load_base().eval().requires_grad_(False)
    base_hash=c.tensor_state_hash(base)
    torch.manual_seed(cfg.seed);control=c.Controller(width=cfg.controller_width)
    initial_control_hash=c.tensor_state_hash(control)
    optimizer=torch.optim.Adam(control.parameters(),lr=cfg.lr)
    reward_model,_=load_evaluators();evaluator=Evaluator(cfg.split)
    fit_pixels,fit_labels,fit_indices=load_data('fit')
    source_mask=fit_labels==int(task['source_label'])
    source_pixels=fit_pixels[source_mask];source_indices=fit_indices[source_mask]
    source_hash=hashlib.sha256(source_indices.numpy().tobytes()).hexdigest();source=c.normalize(source_pixels)
    source_rng=torch.Generator().manual_seed(cfg.seed+15300)
    noise_rng=torch.Generator().manual_seed(cfg.seed+15400)
    times_rng=torch.Generator().manual_seed(cfg.seed+15500)
    ea_rng=torch.Generator().manual_seed(cfg.seed+15600)
    oracle_rng=torch.Generator().manual_seed(cfg.seed+15700)
    oracle=None;oracle_subset=None
    if cfg.method=='gt_matching':
        target_rows,oracle_subset=select_oracle_subset(fit_pixels,fit_labels,fit_indices,task,reward_model=reward_model)
        oracle=GTBridgeMatching(task,source_pixels,fit_pixels[target_rows],source_indices,fit_indices[target_rows],c.normalize)
    counters=dict(training_reward_queries=0,learning_hard_reward_queries=0,diagnostic_hard_reward_queries=0,
        eval_reward_queries=0,smooth_reward_evaluations=0,optimizer_updates=0,training_seconds=0.0,
        evaluation_seconds=0.0,controller_rollout_transitions=0,rollout_stochastic_transitions=0,
        rollout_deterministic_transitions=0,base_drift_evaluations=0,base_vjp_examples=0,
        controller_forward_examples=0,evaluation_transitions=0,target_sample_exposures=0,
        source_sample_exposures=0,matching_training_points=0,
        oracle_setup_classifier_evaluations=0 if oracle_subset is None else oracle_subset['oracle_setup_classifier_evaluations'])
    counters['setup_seconds']=time.perf_counter()-started
    trace=[];logs=[];batch=0;current_training_start=None;final=None;failure=None

    def score(y):
        if not torch.isfinite(y).all(): raise FloatingPointError('Nonfinite raw endpoint before hard scoring')
        with torch.no_grad():
            result=hard_reward(c.denormalize(y.reshape(-1,1024)),reward_model,task['target_label'],task['threshold']).reshape(y.shape[:2])
        count=result.numel();counters['training_reward_queries']+=count
        counters['diagnostic_hard_reward_queries' if cfg.method=='am' else 'learning_hard_reward_queries']+=count
        return result

    def rollout(x0,noise,shift=None):
        result=c.rollout(base,control,x0,noise,int(task['stage']),shift=shift)
        count=noise.shape[0]*noise.shape[1]
        counters['controller_rollout_transitions']+=count*c.N
        counters['rollout_stochastic_transitions']+=count*c.K
        counters['rollout_deterministic_transitions']+=count
        counters['base_drift_evaluations']+=count*c.N
        counters['controller_forward_examples']+=count*c.K
        if any(not torch.isfinite(v).all() for v in result):
            raise FloatingPointError('Nonfinite sampled trajectory or control')
        return result

    def evaluate(n,seed):
        tick=time.perf_counter();result=evaluator.assess(base,control,n=n,seed=seed)
        counters['evaluation_seconds']+=time.perf_counter()-tick
        counters['eval_reward_queries']+=n;counters['evaluation_transitions']+=n*c.N
        finite_tree(result,'evaluation');return result

    def add_trace(step):
        metrics=evaluate(cfg.eval_samples,cfg.eval_seed+cfg.seed)
        trace.append(dict(batch=step,queries=counters['training_reward_queries'],
            optimizer_updates=counters['optimizer_updates'],seconds=counters['training_seconds'],
            elapsed_seconds=time.perf_counter()-started,metrics=metrics))

    def checkpoint(step):
        path=output.parent/'checkpoints'/output.stem/f'update_{step:04d}.pt'
        path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(control=control.state_dict(),config=config,task=task,optimizer_updates=step,base_hash=base_hash),path)

    try:
        add_trace(0)
        for batch in range(1,cfg.batches+1):
            current_training_start=time.perf_counter();paths_per_batch=cfg.groups*cfg.group_size
            if oracle is not None:
                info=oracle.step(control,base,optimizer,oracle_rng,paths_per_batch,max_grad_norm=cfg.grad_clip)
                counters['optimizer_updates']=oracle.updates
                counters['source_sample_exposures']=oracle.source_exposures
                counters['target_sample_exposures']=oracle.target_exposures
                counters['matching_training_points']=oracle.target_exposures
                counters['base_drift_evaluations']+=paths_per_batch
                counters['controller_forward_examples']+=paths_per_batch
                info.update(batch=batch,method='gt_matching')
            else:
                rows=torch.randint(len(source),(cfg.groups,),generator=source_rng);x0=source[rows]
                counters['source_sample_exposures']+=cfg.groups
                noise=torch.randn(cfg.groups,cfg.group_size,c.K,1024,generator=noise_rng)
                selected=torch.randperm(c.K,generator=times_rng)[:cfg.time_samples].sort().values
                is_ea=cfg.method=='ea_grpo' or (cfg.method=='ea_anneal' and batch<cfg.ea_end)
                weight=1.0
                if cfg.method=='ea_anneal' and batch>cfg.ea_start:
                    weight=max(0.0,(cfg.ea_end-batch)/(cfg.ea_end-cfg.ea_start))
                shift=torch.zeros_like(noise);trigger=torch.zeros(cfg.groups,dtype=torch.bool)
                if is_ea:
                    first_paths,first_u,first_y=rollout(x0,noise[:,:4]);first_r=score(first_y)
                    trigger=first_r.sum(1)==0;direction=c.exploration_directions(cfg.groups,4,ea_rng)
                    envelope=torch.sin(math.pi*(torch.arange(c.K)+.5)/c.K)
                    proposal_shift=(cfg.ea_amplitude*weight*direction*envelope[None,None,:,None]*trigger[:,None,None,None])
                    shift[:,4:]=proposal_shift
                    second_paths,second_u,second_y=rollout(x0,noise[:,4:],proposal_shift);second_r=score(second_y)
                    paths=torch.cat((first_paths,second_paths),1);old_u=torch.cat((first_u,second_u),1)
                    rewards=torch.cat((first_r,second_r),1)
                else:
                    paths,old_u,endpoint=rollout(x0,noise);rewards=score(endpoint)
                with torch.no_grad():
                    cost=.5*old_u.square().sum(-1);values=rewards[:,:,None]-cfg.beta*c.future_sum(cost)
                    if is_ea:
                        pilot_adv=c.loo(values[:,:4]);bonus=cfg.ea_bonus*weight*trigger[:,None]*rewards[:,4:]
                        proposal_adv=values[:,4:]+bonus[:,:,None]-values[:,:4].mean(1,keepdim=True)
                        advantages=torch.cat((pilot_adv,proposal_adv),1)
                    elif cfg.method=='flow_grpo':
                        a=(rewards-rewards.mean(1,keepdim=True))/(rewards.std(1,keepdim=True,unbiased=False)+1e-4)
                        advantages=a[:,:,None].expand_as(cost)
                    elif cfg.method=='dpok': advantages=c.loo(rewards)[:,:,None].expand_as(cost)
                    else: advantages=c.loo(values)
                    state=paths[:,:,selected,:].reshape(-1,1024).detach()
                    local_time=(selected.float()*c.H)[None,None,:].expand(cfg.groups,cfg.group_size,-1).reshape(-1)
                    old=old_u[:,:,selected,:].reshape(-1,1024).detach()
                    innovation=(noise+shift)[:,:,selected,:].reshape(-1,1024).detach()
                    advantage=advantages[:,:,selected].reshape(-1).detach()
                control.train();optimizer.zero_grad(set_to_none=True);new=control(state,local_time)
                counters['controller_forward_examples']+=len(state);kl_step=.5*new.square().sum(-1)
                if cfg.method=='ram_local':
                    target=c.local_ram_target(base,state,local_time,innovation,advantage,cfg.beta,int(task['stage']))
                    counters['base_drift_evaluations']+=len(state);counters['base_vjp_examples']+=len(state)
                    loss=.5*(new-target).square().sum(-1).mean()
                elif cfg.method=='am':
                    target=c.adjoint_targets(base,paths,reward_model,task,cfg.beta,selected).reshape(-1,1024)
                    counters['smooth_reward_evaluations']+=paths_per_batch
                    counters['base_drift_evaluations']+=paths_per_batch*c.N
                    counters['base_vjp_examples']+=paths_per_batch*c.N
                    loss=.5*(new-target).square().sum(-1).mean()
                elif cfg.method=='dpok':
                    # Centered Gaussian log density, not an importance ratio.
                    logp=c.ratio_log(innovation,old,new)
                    loss=-(logp*advantage).mean()+cfg.beta*kl_step.mean()
                else:
                    logratio=c.ratio_log(innovation,old,new);ratio=logratio.exp()
                    surrogate=torch.minimum(ratio*advantage,ratio.clamp(1-cfg.clip,1+cfg.clip)*advantage)
                    loss=-surrogate.mean()+cfg.beta*kl_step.mean()
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite '+cfg.method+' loss')
                loss.backward();gradient_norm=torch.nn.utils.clip_grad_norm_(control.parameters(),cfg.grad_clip)
                if not torch.isfinite(gradient_norm): raise FloatingPointError('Nonfinite gradient-clipping norm')
                optimizer.step();counters['optimizer_updates']+=1
                if any(not torch.isfinite(p).all() for p in control.parameters()):
                    raise FloatingPointError('Nonfinite controller weights')
                if any(p.grad is not None for p in base.parameters()):
                    raise RuntimeError('A frozen base parameter unexpectedly received a gradient')
                with torch.no_grad():
                    exploratory_successes=int((rewards[:,4:]*trigger[:,None]).sum()) if is_ea else 0
                    info=dict(batch=batch,method=cfg.method,loss=float(loss.detach()),gradient_norm=float(gradient_norm),
                        reward_mean=float(rewards.mean()),reward_successes=int(rewards.sum()),scored_paths=paths_per_batch,
                        all_fail_group_fraction=float((rewards.sum(1)==0).float().mean()),
                        all_success_group_fraction=float((rewards.sum(1)==cfg.group_size).float().mean()),
                        mixed_reward_group_fraction=float((rewards.min(1).values!=rewards.max(1).values).float().mean()),
                        advantage_mean=float(advantage.mean()),advantage_sd=float(advantage.std(unbiased=False)),
                        sampled_path_control_cost=float(cost.sum(-1).mean()),sampled_path_control_cost_max=float(cost.sum(-1).max()),
                        control_rms=float(old_u.square().mean().sqrt()),ea_branch_active=bool(is_ea),ea_weight=weight if is_ea else 0.0,
                        pilot_failed_groups=int(trigger.sum()),exploration_trigger_fraction=float(trigger.float().mean()),
                        exploratory_paths=int(trigger.sum())*4 if is_ea else 0,exploratory_successes=exploratory_successes,
                        exploration_shift_energy=float(.5*shift.square().sum((-1,-2)).mean()),selected_time_indices=selected.tolist())
                finite_tree(info,'batch_diagnostics')
            counters['training_seconds']+=time.perf_counter()-current_training_start;current_training_start=None
            info['training_seconds']=counters['training_seconds'];info['queries']=counters['training_reward_queries']
            info['optimizer_updates']=counters['optimizer_updates'];logs.append(info)
            if batch%cfg.eval_every==0 or batch==cfg.batches:
                add_trace(batch)
                if cfg.save_checkpoints: checkpoint(batch)
                print(json.dumps(dict(progress=output.name,method=cfg.method,seed=cfg.seed,batch=batch,
                    queries=counters['training_reward_queries'],reward=trace[-1]['metrics']['reward'],sw1=trace[-1]['metrics']['sw1_global'])),flush=True)
        final=evaluate(cfg.final_samples,cfg.eval_seed+cfg.seed+10000)
    except (FloatingPointError,RuntimeError) as error:
        if current_training_start is not None: counters['training_seconds']+=time.perf_counter()-current_training_start
        if oracle is not None:
            counters['optimizer_updates']=oracle.updates;counters['source_sample_exposures']=oracle.source_exposures
            counters['target_sample_exposures']=oracle.target_exposures;counters['matching_training_points']=oracle.target_exposures
        failure=dict(type=type(error).__name__,message=str(error),batch=batch,queries=counters['training_reward_queries'],
                     optimizer_updates=counters['optimizer_updates'])
    base_after=c.tensor_state_hash(base)
    if base_after!=base_hash: raise RuntimeError('Frozen pretrained weights changed')
    counters['total_seconds']=time.perf_counter()-started
    auc=dict(reward_queries=None if oracle is not None else normalized_aucs(trace,'queries'),
             updates=normalized_aucs(trace,'optimizer_updates'),seconds=normalized_aucs(trace,'seconds'))
    record=dict(schema_version=1,config=config,task_config_sha256=task_hash,task=task,
        status='failed' if failure is not None else 'completed',base_hash_before=base_hash,base_hash_after=base_after,
        initial_controller_hash=initial_control_hash,final_controller_hash=c.tensor_state_hash(control),
        trainable_parameters=sum(p.numel() for p in control.parameters()),source_fit_count=len(source),source_fit_indices_sha256=source_hash,
        source_distribution_policy='Unchanged FIT source sampling; within-source groups retain every endpoint.',
        runner_code_sha256=RUNNER_CODE_SHA256,
        task_reward_policy=('Privileged terminal smooth reward with reward gradients; hard scores are diagnostics only.'
            if cfg.method=='am' else 'Privileged FIT target matching; no learning reward queries.' if oracle is not None
            else 'Strictly terminal hard binary reward; no intermediate task rewards or reward gradients.'),
        oracle_data_access='Real FIT target subtype samples' if oracle is not None else 'No target samples in optimizer',
        image_corrector='None. Global frozen-output tilt is evaluation only, not guaranteed by conditional RL.',
        trace=trace,final=final,costs=counters,batch_diagnostics=logs,failure=failure,oracle_subset=oracle_subset,
        oracle_metadata=None if oracle is None else oracle.metadata(),
        objective_time_convention='Uniform sampled stochastic steps; loss averages sampled times and trajectories.',
        ea_policy='Exploratory paths use epsilon+shift in ratios, without full behavior importance weights; biased surrogate.',
        auc=auc if failure is None else None,partial_auc=auc if failure is not None else None,
        auc_reward_queries=auc['reward_queries']['reward'] if failure is None and auc['reward_queries'] is not None else None,
        auc_sw1_global_queries=auc['reward_queries']['sw1_global'] if failure is None and auc['reward_queries'] is not None else None,
        auc_axis_note='Oracle query AUC undefined (zero queries). AM hard-score query AUC is diagnostic; smooth gradients drive learning. Time AUC excludes evaluation and setup.')
    finite_tree(record);output.parent.mkdir(parents=True,exist_ok=True)
    if failure is None:
        target=output.with_suffix('.pt');temp=target.with_suffix('.pt.tmp')
        torch.save(dict(control=control.state_dict(),config=config,task=task,base_hash=base_hash),temp);temp.replace(target)
    atomic_json(output,record)
    print(json.dumps(dict(status=record['status'],file=output.name,queries=counters['training_reward_queries'],
                          optimizer_updates=counters['optimizer_updates'],failure=failure)),flush=True)
    return record

def run_one(config_path,output_path):
    return train(json.loads(Path(config_path).read_text()),Path(output_path))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();run_one(a.config,a.out)
