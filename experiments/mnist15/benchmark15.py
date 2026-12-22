"""Standalone inference timing, no optimizer updates and no reward queries."""
import json,time,statistics
from pathlib import Path
import torch
import core15 as c
from data15 import load_data
ROOT=Path(__file__).resolve().parent

def main():
    torch.set_num_threads(1);torch.manual_seed(15997)
    base=c.load_base().eval().requires_grad_(False);controller=c.Controller().eval()
    pixels,labels,_=load_data('fit');source=c.normalize(pixels[labels==1][:4]);rows=[]
    for threads in (1,2):
        torch.set_num_threads(threads)
        for paths in (8,32):
            groups=paths//8;noise=torch.randn(groups,8,c.K,1024,generator=torch.Generator().manual_seed(15998))
            for label,control in [('frozen_base',None),('with_residual_cnn',controller)]:
                c.rollout(base,control,source[:groups],noise,0,store=False)
                trials=[]
                for _ in range(3):
                    wall=time.perf_counter();cpu=time.process_time()
                    c.rollout(base,control,source[:groups],noise,0,store=False)
                    trials.append(dict(wall_seconds=time.perf_counter()-wall,cpu_seconds=time.process_time()-cpu))
                row=dict(threads=threads,model=label,paths=paths,steps=c.N,trials=trials,
                    median_wall_seconds=statistics.median(t['wall_seconds'] for t in trials),
                    median_cpu_seconds=statistics.median(t['cpu_seconds'] for t in trials))
                rows.append(row);print(json.dumps(row),flush=True)
    result=dict(threads_tested=[1,2],main_workers_active=False,training_updates=0,reward_queries=0,
        caveat='Standalone within this shared execution environment, not a universal hardware benchmark. Noise preparation, classifier, metrics and preprocessing excluded; controller initialized at zero but evaluated normally.',rows=rows)
    (ROOT/'results/inference_timing.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
