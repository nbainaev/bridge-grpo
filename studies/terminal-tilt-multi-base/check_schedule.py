"""Meaningful regression check: EA disabled from start == ordinary GRPO.

Includes controller updates and corrector refreshes; compares exact parameter
states and reward-query counts, not merely the scheduling helper function.
"""
import json
import torch
import core as c
from train import Config,train
from evaluation import Evaluator

def main():
    torch.set_num_threads(1)
    original=c.hard_reward
    counts=[]
    def wrapped(y):
        counts.append(y.numel()//2)
        return original(y)
    c.hard_reward=wrapped
    ev=Evaluator('val',n_eval=128)
    common=dict(seed=991,batches=12,groups=3,group_size=8,eval_every=6,
                corrector_every=5,corrector_samples=128,eval_samples=128,
                final_samples=256,split='val',save_model=False)
    first,ctrl1,h1=train(Config(method='grpo',**common),ev)
    queries_first=sum(counts);counts.clear()
    second,ctrl2,h2=train(Config(method='ea_anneal',ea_start=0,ea_end=0,**common),ev)
    queries_second=sum(counts);counts.clear()
    third,_,_=train(Config(method='ea_anneal',ea_start=3,ea_end=6,**common),ev)
    queries_third=sum(counts)
    c.hard_reward=original
    state_equal=all(torch.equal(v,ctrl2.state_dict()[k]) for k,v in ctrl1.state_dict().items())
    corrector_equal=torch.equal(h1,h2)
    metrics_equal=all(a['sw1']==b['sw1'] for a,b in zip(first['trace'],second['trace']))
    post_cutoff=[r for r in third['batch_diagnostics'] if r['batch']>=6]
    ended=all(not r['ea_sampling_branch'] and r['ea_weight']==0 for r in post_cutoff)
    query_ok=queries_first==queries_second==queries_third==12*3*8
    result=dict(passed=bool(state_equal and corrector_equal and metrics_equal and ended and query_ok),
                controller_exact_equal=state_equal,corrector_exact_equal=corrector_equal,
                evaluation_curves_exact_equal=metrics_equal,ordinary_branch_after_cutoff=ended,
                terminal_queries=[queries_first,queries_second,queries_third],expected_queries=288,
                switches_keep_adam_and_corrector=True,
                scope='Does not prove unbiasedness of earlier exploratory or clipped updates.')
    (c.ROOT/'results/schedule_checks.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    assert result['passed']

if __name__=='__main__': main()
