"""CPU thread-allocation probe, no reward or optimization and only FIT sources."""
import json,time,statistics
from pathlib import Path
import torch
import core15 as c
from data15 import load_data
ROOT=Path(__file__).resolve().parent
def main():
    torch.manual_seed(16000);torch.set_num_threads(2)
    base=c.load_base().eval().requires_grad_(False);control=c.Controller().eval()
    x,y,_=load_data('fit');x=c.normalize(x[y==1][:4]);z=torch.randn(4,8,c.K,1024,generator=torch.Generator().manual_seed(16001))
    warmed=set();trials=[]
    for threads in (1,2,2,1):
        torch.set_num_threads(threads)
        if threads not in warmed:c.rollout(base,control,x,z,0,store=False);warmed.add(threads)
        wall=time.perf_counter();cpu=time.process_time();c.rollout(base,control,x,z,0,store=False)
        r=dict(threads=threads,wall=time.perf_counter()-wall,cpu=time.process_time()-cpu)
        trials.append(r);print(json.dumps(r),flush=True)
    result=dict(paths=32,steps=30,reward_queries=0,optimizer_updates=0,order=[1,2,2,1],
        context='During three-worker main; API/runtime allocation diagnostic, not a model hyperparameter search.',trials=trials,
        median={str(t):{k:statistics.median(r[k] for r in trials if r['threads']==t) for k in ('wall','cpu')} for t in (1,2)})
    (ROOT/'results/thread_probe.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
