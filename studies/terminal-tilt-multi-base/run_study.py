"""Precommitted bridge14 design: tune on legacy, test on 3 independent bases.

Tuning and main both use 300 batches. Six independently tuned methods receive
12 configurations x 2 seeds each. EA warm-start inherits fixed-EA optimizer
settings; its 25-to-50 anneal is fixed before examining held-out bases.
"""
import argparse,json,shutil
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
import numpy as np
import torch
from train import Config,run_one,prepare_context
from core import ROOT,root_for,load_base

METHODS=['dpok','flow_grpo','ram_local','grpo','ea_grpo','am']
MAIN_METHODS=METHODS+['ea_anneal']
BASES=['401','402','403']
CONTROLLER_SEEDS=list(range(201,211))

def settings(method):
    if method=='dpok':
        return [dict(lr=lr,epochs=1) for lr in [.00025,.0005,.00075,.001,.0015,.002,.003,.004,.006,.008,.012,.016]]
    if method=='flow_grpo':
        return ([dict(lr=lr,epochs=4,kl_scale=kl) for lr in [.002,.004,.008] for kl in [.001,.01,.1]]+
                [dict(lr=.002,epochs=4,kl_scale=.3),dict(lr=.004,epochs=4,kl_scale=1.),dict(lr=.002,epochs=4,kl_scale=3.)])
    if method=='am':
        return [dict(lr=lr,epochs=4,steepness=k) for lr in [.0005,.001,.002,.004] for k in [2.,5.,10.]]
    return [dict(lr=lr,epochs=ep) for lr in [.001,.002,.004,.008] for ep in [1,4,8]]

def prepare_one(base_id):
    from evaluation import prepare_evaluation
    torch.set_num_threads(1)
    dest=root_for(base_id);(dest/'models').mkdir(parents=True,exist_ok=True)
    src=ROOT/'pretrain_work'/f'seed{base_id}'
    for a,b in [('base.pt','base.pt'),('pretraining.json','pretraining.json')]:
        if not (dest/'models'/b).exists(): shutil.copyfile(src/a,dest/'models'/b)
    base=load_base(base_id)
    prepare_context(base,base_id)
    report=prepare_evaluation(base,n_ref=65536,base_id=base_id)
    print(json.dumps(dict(prepared=base_id,stats=report['splits']['test'])),flush=True)

def make_jobs(phase):
    jobs=[];cfgdir=ROOT/'configs'/phase;outdir=ROOT/'results'/phase
    cfgdir.mkdir(parents=True,exist_ok=True);outdir.mkdir(parents=True,exist_ok=True)
    if phase=='tune':
        for idx in range(12):
            for method in METHODS:
                pars=settings(method)[idx]
                for seed in [31,32]:
                    tag=f'{method}_h{idx}_s{seed}'
                    cfg=Config(method=method,base_id='legacy',seed=seed,batches=300,eval_every=20,
                               final_samples=4096,split='val',label=tag,save_model=False,**pars)
                    path=cfgdir/(tag+'.json');path.write_text(json.dumps(asdict(cfg),indent=2))
                    jobs.append((str(path),str(outdir/(tag+'.json'))))
    elif phase=='main':
        chosen=json.loads((ROOT/'results/selected.json').read_text())
        for base_id in BASES:
            for seed in CONTROLLER_SEEDS:
                for method in MAIN_METHODS:
                    pars=chosen['ea_grpo' if method=='ea_anneal' else method]['parameters']
                    tag=f'{method}_b{base_id}_s{seed}'
                    cfg=Config(method=method,base_id=base_id,seed=seed,batches=300,eval_every=20,
                               label=tag,ea_start=25,ea_end=50,**pars)
                    path=cfgdir/(tag+'.json');path.write_text(json.dumps(asdict(cfg),indent=2))
                    jobs.append((str(path),str(outdir/(tag+'.json'))))
    elif phase=='mechanism':
        chosen=json.loads((ROOT/'results/selected.json').read_text())
        pars=chosen['ea_grpo']['parameters']
        for seed in range(41,49):
            for name,method,extra in [
                ('ea_full','ea_grpo',{}),('ea_drift_only','ea_grpo',{'ea_bonus':0.}),
                ('split_only','ea_grpo',{'ea_amplitude':0.,'ea_bonus':0.}),
                ('grpo_matched','grpo',{}),('ea_warm','ea_anneal',{})]:
                tag=f'{name}_s{seed}'
                cfg=Config(method=method,base_id='legacy',seed=seed,batches=300,eval_every=20,
                           split='val',final_samples=4096,label=tag,save_model=False,**pars,**extra)
                path=cfgdir/(tag+'.json');path.write_text(json.dumps(asdict(cfg),indent=2))
                jobs.append((str(path),str(outdir/(tag+'.json'))))
    return jobs

def select():
    selected={};rows=[]
    for method in METHODS:
        candidates=[]
        for idx,pars in enumerate(settings(method)):
            rs=[json.loads((ROOT/f'results/tune/{method}_h{idx}_s{s}.json').read_text()) for s in [31,32]]
            failed=[r['failure'] for r in rs if r.get('status')=='failed']
            row=dict(method=method,id=idx,parameters=pars,
                     eligible=not failed,failed_runs=failed,
                     mean_validation_auc=float(np.mean([r['auc_sw1_queries'] for r in rs])) if not failed else None,
                     seed_aucs=[r.get('auc_sw1_queries') for r in rs],
                     mean_final_sw1=float(np.mean([r['final']['sw1'] for r in rs])) if not failed else None)
            candidates.append(row);rows.append(row)
        selected[method]=min([r for r in candidates if r['eligible']],key=lambda r:r['mean_validation_auc'])
    selected['ea_anneal']=dict(parameters=selected['ea_grpo']['parameters'],
        reason='Inherits fixed-EA optimizer settings. Fixed full EA1-25, linear taper26-49, exact GRPO50-300.')
    (ROOT/'results/tuning_table.json').write_text(json.dumps(rows,indent=2))
    (ROOT/'results/selected.json').write_text(json.dumps(selected,indent=2))
    print(json.dumps(selected,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','tune','main','select','mechanism'],required=True)
    p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    if args.phase=='select': select();return
    if args.phase=='prepare':
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for r in pool.map(prepare_one,BASES): pass
        return
    jobs=make_jobs(args.phase)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs={pool.submit(run_one,*job):job for job in jobs}
        for i,future in enumerate(as_completed(fs),1):
            future.result();print(f'PROGRESS {args.phase} {i}/{len(jobs)}',flush=True)
    if args.phase=='tune': select()

if __name__=='__main__': main()
