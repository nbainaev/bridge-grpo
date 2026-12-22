import torch
from bridge_grpo import load_base, Net, source, generator, rollout, hard_reward
from bridge_grpo.core import ROOT
base=load_base("401")
ctrl=Net(64,zero=True)
rng=generator(123); x,_=source(3,rng); eps=torch.randn(3,2,40,2,generator=rng)
paths,_=rollout(base,ctrl,x,eps)
r=hard_reward(paths[:,:,-1])
assert paths.shape==(3,2,41,2) and r.shape==(3,2) and torch.isfinite(paths).all()
print("CPU smoke OK",tuple(paths.shape),"terminal reward",r.tolist())
