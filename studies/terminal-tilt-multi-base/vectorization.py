"""Equivalent speculative vectorization of the fixed 4+4 EA sampler.

This file is NOT part of the 210 main training runs. It is an isolated sampler
microbenchmark, not an end-to-end training speed measurement. It preserves
EA's existing biased update inputs; it does not correct its off-policy bias.

Sequential EA: sample four pilots, inspect their terminal rewards, then sample
four proposals per group (shifted only in all-failed groups).
Speculative EA: sample all eight unshifted, inspect ONLY four pilots, replace
the last four paths in all-failed groups with shifted paths using their SAME
noise, then inspect only the retained four proposal rewards. Thus each method
makes exactly eight terminal queries per group, while speculation adds four
paths of SDE work for each all-failed group.
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import t as student_t

import core as c


def _shift(noise, directions, fail, amplitude=3.0, weight=1.0):
    b,g,n,d = noise.shape
    if g != 8 or n != c.N or d != 2 or directions.shape != (b,4,1,2):
        raise ValueError('Expected noise[B,8,N,2] and directions[B,4,1,2].')
    direction = directions / directions.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    envelope = torch.sin(math.pi*(torch.arange(c.N)+0.5)/c.N)[None,None,:,None]
    return weight*amplitude*direction*envelope*fail[:,None,None,None]


def _result(paths, controls, r0, r1, eps, shift, fail, transitions):
    return dict(paths=paths, controls=controls, raw=torch.cat((r0,r1),dim=1),
                eps_ratio=torch.cat((eps[:,:4],eps[:,4:]+math.sqrt(c.DT)*shift),dim=1),
                fail=fail, good=(r1==0)&fail[:,None],
                sde_transitions=int(transitions),reward_queries=int(8*len(fail)))


@torch.no_grad()
def sequential_ea(base,ctrl,starts,noise,directions,amplitude=3.,weight=1.,reward=c.hard_reward):
    """Reference 4+4 sampler, identical mechanics to train.py's active EA."""
    b = len(starts)
    p0,u0 = c.rollout(base,ctrl,starts,noise[:,:4])
    r0 = reward(p0[:,:,-1])
    fail = (r0<0).all(dim=1)
    shift = _shift(noise,directions,fail,amplitude,weight)
    p1,u1 = c.rollout(base,ctrl,starts,noise[:,4:],shift=shift)
    r1 = reward(p1[:,:,-1])
    return _result(torch.cat((p0,p1),1),torch.cat((u0,u1),1),
                   r0,r1,noise,shift,fail,b*8*c.N)


@torch.no_grad()
def speculative_ea(base,ctrl,starts,noise,directions,amplitude=3.,weight=1.,reward=c.hard_reward):
    """One vectorized unshifted batch, then only failed groups are replaced.

    Crucially, unshifted proposals of failed groups are NEVER reward-scored.
    No discarded output affects fail/good/raw or any update input.
    """
    b = len(starts)
    paths,controls = c.rollout(base,ctrl,starts,noise)
    r0 = reward(paths[:,:4,-1])
    fail = (r0<0).all(dim=1)
    shift = _shift(noise,directions,fail,amplitude,weight)
    nfail = int(fail.sum())
    if nfail:
        p1,u1 = c.rollout(base,ctrl,starts[fail],noise[fail,4:],shift=shift[fail])
        paths[fail,4:] = p1
        controls[fail,4:] = u1
    r1 = reward(paths[:,4:,-1])
    return _result(paths,controls,r0,r1,noise,shift,fail,
                   b*8*c.N+nfail*4*c.N)


class CountingOracle:
    """Check query accounting and that only retained endpoints are scored."""
    def __init__(self,mode='hard'):
        self.mode=mode;self.endpoints=[];self.queries=0
    def __call__(self,endpoints):
        self.queries+=endpoints.numel()//2
        self.endpoints.append(endpoints.detach().clone())
        if self.mode=='all_fail': return torch.full(endpoints.shape[:-1],-5.)
        if self.mode=='all_success': return torch.zeros(endpoints.shape[:-1])
        return c.hard_reward(endpoints)


def compare_outputs(a,b,atol=1e-5):
    errors={}
    for key in ['paths','controls','raw','eps_ratio']:
        torch.testing.assert_close(a[key],b[key],atol=atol,rtol=2e-6)
        errors[key]=float((a[key]-b[key]).abs().max())
    for key in ['fail','good']:
        if not torch.equal(a[key],b[key]):
            raise AssertionError(f'Decision mask differs: {key}')
    groups=len(a['fail']);failed=int(a['fail'].sum())
    assert a['reward_queries']==b['reward_queries']==8*groups
    assert a['sde_transitions']==8*groups*c.N
    assert b['sde_transitions']==8*groups*c.N+4*failed*c.N
    return errors


def make_inputs(groups,seed):
    g=c.generator(seed)
    starts,_=c.source(groups,g)
    noise=torch.randn(groups,8,c.N,2,generator=g)
    directions=torch.randn(groups,4,1,2,generator=g)
    return starts,noise,directions


def check():
    torch.set_num_threads(1);torch.manual_seed(202614)
    base=c.load_base('401')
    zero=c.Net(64,zero=True).eval().requires_grad_(False)
    nonzero=c.Net(64,zero=False).eval().requires_grad_(False)
    with torch.no_grad():
        nonzero.net[-1].weight.mul_(.3);nonzero.net[-1].bias.mul_(.1)
    fixture=make_inputs(16,202614)
    # Balanced sources ensure both difficult and easy inputs are represented.
    g=c.generator(202615)
    fixture=(c.SOURCE_CENTERS.repeat(4,1)+.19*torch.randn(16,2,generator=g),fixture[1],fixture[2])
    rows=[]
    for ctrl_name,ctrl in [('zero',zero),('nonzero',nonzero)]:
        for oracle_mode in ['hard','all_fail','all_success']:
            qa,qb=CountingOracle(oracle_mode),CountingOracle(oracle_mode)
            a=sequential_ea(base,ctrl,*fixture,reward=qa)
            b=speculative_ea(base,ctrl,*fixture,reward=qb)
            errors=compare_outputs(a,b)
            for oracle,result in [(qa,a),(qb,b)]:
                assert oracle.queries==128 and len(oracle.endpoints)==2
                # The only oracle inputs must be retained pilots and proposals.
                torch.testing.assert_close(oracle.endpoints[0],result['paths'][:,:4,-1],atol=0,rtol=0)
                torch.testing.assert_close(oracle.endpoints[1],result['paths'][:,4:,-1],atol=0,rtol=0)
            failed=int(a['fail'].sum())
            if oracle_mode=='hard': assert 0<failed<16
            elif oracle_mode=='all_fail': assert failed==16
            else: assert failed==0
            rows.append(dict(controller=ctrl_name,oracle=oracle_mode,max_abs_errors=errors,
                             failed_groups=failed,successful_exploratory_paths=int(a['good'].sum()),
                             reward_queries=qa.queries,reference_transitions=a['sde_transitions'],
                             speculative_transitions=b['sde_transitions']))
    result=dict(passed=True,cases=rows,absolute_tolerance=1e-5,relative_tolerance=2e-6,
                conclusion='Same paths/update inputs within float batching error; exactly 8 terminal queries/group; discarded speculative proposals never scored.')
    print(json.dumps(result,indent=2))
    return result


def assert_training_idle():
    """Refuse known project training processes; still report system load."""
    names={'run_study.py','continue_pipeline.py','train.py','pretrain14.py'}
    running=[]
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit() or int(entry.name)==os.getpid(): continue
        try:
            args=(entry/'cmdline').read_bytes().split(b'\0')
            args=[a.decode(errors='replace') for a in args if a]
            if any(Path(a).name in names for a in args):
                running.append(dict(pid=int(entry.name),args=args))
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            continue
    if running:
        raise RuntimeError('Microbenchmark requires idle training processes: '+json.dumps(running))


def load_controller(base_id,state):
    model=c.Net(64,zero=True)
    if state=='warm':
        path=c.ROOT/'results/main'/f'ea_grpo_b{base_id}_s201.pt'
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data['config']['method']!='ea_grpo' or str(data['config']['base_id'])!=str(base_id) or data['config']['seed']!=201:
            raise ValueError(f'Unexpected checkpoint metadata: {path}')
        model.load_state_dict(data['control'])
    return model.eval().requires_grad_(False)


def _summary(values):
    x=np.asarray(values,dtype=float);n=len(x)
    se=float(x.std(ddof=1)/math.sqrt(n)) if n>1 else 0.
    ci=float(student_t.ppf(.975,n-1)*se) if n>1 else 0.
    return dict(mean=float(x.mean()),median=float(np.median(x)),sd=float(x.std(ddof=1)) if n>1 else 0.,
                ci95_half=ci,n=n,min=float(x.min()),max=float(x.max()))


def benchmark(groups=(12,),blocks=24,batches_per_block=4):
    if blocks<4 or batches_per_block<1: raise ValueError('Need >=4 ABBA blocks and >=1 batch/block.')
    torch.set_num_threads(1);torch.manual_seed(202614)
    assert_training_idle()
    expected=[c.ROOT/'results/main'/f'ea_grpo_b{base}_s201.pt' for base in ['401','402','403']]
    if not all(p.exists() for p in expected): raise FileNotFoundError('Wait for all three final EA controller checkpoints.')
    rows=[];total_start=time.perf_counter();load_start=os.getloadavg()
    for b in groups:
        # Inputs are shared across bases and cold/warm states, and generated
        # outside all timed regions. Four ABBA members reuse each block exactly.
        fixtures=[[make_inputs(b,940000+1000*bi+j) for j in range(batches_per_block)]
                  for bi in range(blocks)]
        for base_id in ['401','402','403']:
            base=c.load_base(base_id)
            for state in ['cold','warm']:
                ctrl=load_controller(base_id,state)
                a=sequential_ea(base,ctrl,*fixtures[0][0])
                z=speculative_ea(base,ctrl,*fixtures[0][0])
                error=compare_outputs(a,z)
                times_a=[];times_b=[];fail_count=0;good_count=0
                transitions_a=0;transitions_b=0;queries=0
                for block in fixtures:
                    block_a=[];block_b=[];last_a=None;last_b=None
                    # ABBA controls short-term timing drift while using the
                    # same frozen weights and exact same inputs/noise/shifts.
                    for label,fn in [('A',sequential_ea),('B',speculative_ea),('B',speculative_ea),('A',sequential_ea)]:
                        t0=time.perf_counter_ns()
                        output=[fn(base,ctrl,*fixture) for fixture in block]
                        elapsed=(time.perf_counter_ns()-t0)*1e-9/len(block)
                        (block_a if label=='A' else block_b).append(elapsed)
                        if label=='A': last_a=output
                        else: last_b=output
                    times_a.append(float(np.mean(block_a)));times_b.append(float(np.mean(block_b)))
                    # Count each unique batch once, not its timing repetitions.
                    for a,z in zip(last_a,last_b):
                        fail_count+=int(a['fail'].sum());good_count+=int(a['good'].sum())
                        transitions_a+=a['sde_transitions'];transitions_b+=z['sde_transitions']
                        queries+=a['reward_queries']
                unique_batches=blocks*batches_per_block
                speedups=np.array(times_a)/np.array(times_b)
                row=dict(base_id=base_id,controller=state,controller_seed=201 if state=='warm' else None,
                         groups=b,paths_per_group=8,euler_steps=c.N,blocks=blocks,batches_per_block=batches_per_block,
                         terminal_queries_per_batch=queries/unique_batches,
                         failed_group_fraction=fail_count/(unique_batches*b),
                         successful_exploratory_fraction=good_count/(unique_batches*b*4),
                         sequential_sde_transitions_per_batch=transitions_a/unique_batches,
                         speculative_sde_transitions_per_batch=transitions_b/unique_batches,
                         sde_transition_ratio=transitions_b/transitions_a,
                         sequential_seconds_per_batch=_summary(times_a),
                         speculative_seconds_per_batch=_summary(times_b),
                         paired_block_speedup=_summary(speedups),
                         ratio_mean_seconds=float(np.mean(times_a)/np.mean(times_b)),
                         first_fixture_max_abs_errors=error)
                rows.append(row)
                print(json.dumps(row),flush=True)
    assert_training_idle()
    result=dict(scope='Isolated sampler microbenchmark, not end-to-end training speed; not used in 210 main runs.',
                protocol='Frozen controllers; CPU threads1; pre-generated common inputs/noise/directions; ABBA per block; untimed warmup.',
                exact_query_cost='8 terminal evaluations/group for either method; discarded normal proposals never scored.',
                compute_cost='Reference8BN transitions; speculative8BN+4FN where F is number of all-failed pilot groups.',
                numerical_note='Equivalent in exact arithmetic; dense GEMM batching causes small floating-point differences.',
                timing_interval='95% Student-t across ABBA timing blocks; describes timing variability, not training-seed or hardware generalization.',
                isolation='Guard excludes known project training scripts; no guarantee against unrelated OS workload.',
                threads=torch.get_num_threads(),torch_version=torch.__version__,
                system_load_start=list(load_start),system_load_end=list(os.getloadavg()),
                seconds_total=time.perf_counter()-total_start,rows=rows)
    out=c.ROOT/'results/vectorization.json';out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print('Saved '+str(out),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    action=p.add_mutually_exclusive_group(required=True)
    action.add_argument('--check',action='store_true');action.add_argument('--benchmark',action='store_true')
    p.add_argument('--groups',nargs='+',type=int,default=[12])
    p.add_argument('--blocks',type=int,default=24);p.add_argument('--batches-per-block',type=int,default=4)
    args=p.parse_args()
    if args.check: check()
    else: benchmark(tuple(args.groups),args.blocks,args.batches_per_block)
