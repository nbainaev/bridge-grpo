"""Before-update exploration diagnostic at a precommitted amplitude."""
import json,time
from pathlib import Path
import torch
import core15 as c
from data15 import load_data
from evaluators15 import load_evaluators,hard_reward,image_statistics

def main():
    root=Path(__file__).resolve().parent;torch.set_num_threads(2)
    task=json.loads((root/'task_config.json').read_text());base=c.load_base();r,e=load_evaluators()
    x,y,_=load_data('val');x=x[y==task['source_label']]
    gen=torch.Generator().manual_seed(15190);extra=torch.Generator().manual_seed(15191)
    x=x[torch.randperm(len(x),generator=gen)[:64]]
    eps=torch.randn(64,8,c.K,1024,generator=gen)
    directions=c.exploration_directions(64,4,extra)
    env=torch.sin(torch.pi*(torch.arange(c.K)+.5)/c.K)[None,None,:,None]
    total=dict(groups=64,pilot_failed_groups=0,normal_proposal_successes=0,ea_proposal_successes=0,
               normal_groups_any_success=0,ea_groups_any_success=0)
    classes={'normal':[],'ea':[]};tic=time.perf_counter()
    for j in range(0,64,4):
        z=c.normalize(x[j:j+4]);ep=eps[j:j+4]
        _,_,yp=c.rollout(base,None,z,ep[:,:4],task['stage'],store=False)
        rp=hard_reward(c.denormalize(yp.reshape(-1,1024)),r,task['target_label'],task['threshold']).reshape(4,4)
        fail=(rp==0).all(1)
        _,_,yn=c.rollout(base,None,z,ep[:,4:],task['stage'],store=False)
        rn=hard_reward(c.denormalize(yn.reshape(-1,1024)),r,task['target_label'],task['threshold']).reshape(4,4)
        shift=6*directions[j:j+4]*env*fail[:,None,None,None]
        _,_,ye=c.rollout(base,None,z,ep[:,4:],task['stage'],shift=shift,store=False)
        re=hard_reward(c.denormalize(ye.reshape(-1,1024)),r,task['target_label'],task['threshold']).reshape(4,4)
        total['pilot_failed_groups']+=int(fail.sum())
        total['normal_proposal_successes']+=int(rn[fail].sum());total['ea_proposal_successes']+=int(re[fail].sum())
        total['normal_groups_any_success']+=int((rn[fail]>0).any(1).sum())
        total['ea_groups_any_success']+=int((re[fail]>0).any(1).sum())
        for label,ypart in [('normal',yn),('ea',ye)]:
            metrics=image_statistics(c.denormalize(ypart.reshape(-1,1024)),r,e,task['target_label'],task['threshold'])
            classes[label].append(metrics['independent_class'])
        print('probe groups',j+4,'/64',flush=True)
    total.update(amplitude=6.,selection='Fixed a priori; not amplitude tuning.',source_split='val',
        proposal_paths_in_failed_groups=total['pilot_failed_groups']*4,
        normal_proposal_independent_class=float(torch.cat(classes['normal']).mean()),
        ea_proposal_independent_class=float(torch.cat(classes['ea']).mean()),
        terminal_reward_queries=768,seconds=time.perf_counter()-tic)
    (root/'results/ea_first_batch_probe.json').write_text(json.dumps(total,indent=2));print(json.dumps(total,indent=2),flush=True)

if __name__=='__main__':main()
