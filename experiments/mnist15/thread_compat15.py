"""Numerical thread-count compatibility check on fixed FIT inputs/noise."""
import json
from pathlib import Path
import torch
import core15 as c
from data15 import load_data
ROOT=Path(__file__).resolve().parent
def main():
    torch.manual_seed(16002);torch.set_num_threads(2)
    b=c.load_base().eval().requires_grad_(False);u=c.Controller().eval()
    x,y,_=load_data('fit');x=c.normalize(x[y==1][:8]);z=torch.randn(8,1,c.K,1024,generator=torch.Generator().manual_seed(16003));end=[]
    for t in (1,2):
        torch.set_num_threads(t);end.append(c.rollout(b,u,x,z,0,store=False)[2][:,0])
    error=float((end[0]-end[1]).abs().max());pixel=float((c.denormalize(end[0])-c.denormalize(end[1])).abs().max())
    result=dict(paths=8,source='FIT',reward_queries=0,optimizer_updates=0,max_abs_normalized=error,max_abs_pixel=pixel,
        all_finite=all(bool(torch.isfinite(e).all()) for e in end),tolerance_normalized=5e-4,
        caveat='Fixed-input forward numerical check, not bitwise equivalence of entire training trajectories; no reward data used for runtime choice.')
    assert result['all_finite'] and error<result['tolerance_normalized']
    (ROOT/'results/thread_compatibility.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
