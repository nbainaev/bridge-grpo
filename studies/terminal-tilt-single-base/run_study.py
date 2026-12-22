"""Equal trial-count tuning, held-out controller seeds, reproducible configs."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
import numpy as np
from train import Config,run_one
from core import ROOT
METHODS=['dpok','flow_grpo','ram_local','grpo','ea_grpo','am']

def settings(method):
    if method=='dpok':
        return [dict(lr=lr,epochs=1) for lr in [.00025,.0005,.001,.002,.004,.008]]
    if method=='flow_grpo':
        return [dict(lr=lr,epochs=4,kl_scale=kl) for lr in [.0005,.002] for kl in [.3,1.,3.]]
    if method=='am':
        return [dict(lr=lr,epochs=4,steepness=k) for lr in [.0005,.002] for k in [2.,5.,10.]]
    return [dict(lr=lr,epochs=ep) for lr in [.0005,.001,.002] for ep in [1,4]]

def make_jobs(phase):
    jobs=[]
    cfgdir=ROOT/'configs'/phase;outdir=ROOT/'results'/phase
    cfgdir.mkdir(parents=True,exist_ok=True);outdir.mkdir(parents=True,exist_ok=True)
    if phase=='tune':
        for method in METHODS:
            for idx,pars in enumerate(settings(method)):
                for seed in [31,32]:
                    tag=f'{method}_h{idx}_s{seed}'
                    cfg=Config(method=method,seed=seed,batches=75,eval_every=15,
                               final_samples=2048,split='val',label=tag,save_model=False,**pars)
                    path=cfgdir/(tag+'.json');path.write_text(json.dumps(asdict(cfg),indent=2))
                    jobs.append((str(path),str(outdir/(tag+'.json'))))
    else:
        chosen=json.loads((ROOT/'results/selected.json').read_text())
        for method in METHODS+['nocorr']:
            pars=chosen['grpo' if method=='nocorr' else method]['parameters']
            for seed in range(101,111):
                tag=f'{method}_s{seed}'
                cfg=Config(method=method,seed=seed,label=tag,**pars)
                path=cfgdir/(tag+'.json');path.write_text(json.dumps(asdict(cfg),indent=2))
                jobs.append((str(path),str(outdir/(tag+'.json'))))
    return jobs

def select():
    selected={};rows=[]
    for method in METHODS:
        candidates=[]
        for idx,pars in enumerate(settings(method)):
            rs=[json.loads((ROOT/f'results/tune/{method}_h{idx}_s{s}.json').read_text()) for s in [31,32]]
            row=dict(method=method,id=idx,parameters=pars,
                     mean_validation_auc=float(np.mean([r['auc_sw1_queries'] for r in rs])),
                     seed_aucs=[r['auc_sw1_queries'] for r in rs],
                     mean_final_sw1=float(np.mean([r['final']['sw1'] for r in rs])))
            candidates.append(row);rows.append(row)
        selected[method]=min(candidates,key=lambda r:r['mean_validation_auc'])
    (ROOT/'results/tuning_table.json').write_text(json.dumps(rows,indent=2))
    (ROOT/'results/selected.json').write_text(json.dumps(selected,indent=2))
    print(json.dumps(selected,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['tune','main','select'],required=True)
    p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    if args.phase=='select': select();return
    jobs=make_jobs(args.phase)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs={pool.submit(run_one,*job):job for job in jobs}
        for i,future in enumerate(as_completed(fs),1):
            future.result();print(f'PROGRESS {args.phase} {i}/{len(jobs)}',flush=True)
    if args.phase=='tune': select()

if __name__=='__main__': main()
