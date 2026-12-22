"""Discrete pretrained SB-Flow adapter; controls in actual Gaussian noise units."""
from __future__ import annotations
import math
import sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
VENDOR=ROOT/'vendor/mnist_sb_light'
sys.path.insert(0,str(VENDOR))
from bridge_cpu import FrozenBridge, normalize, denormalize, load_scaler

N=30
K=N-1
H=1/N
EPS=10.0
SD=math.sqrt(EPS)*H

class Controller(nn.Module):
    def __init__(self,width=12):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(2,width,3,padding=1),nn.SiLU(),
            nn.Conv2d(width,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,1,3,padding=1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,t):
        image=x.reshape(-1,1,32,32)/10.0
        if not torch.is_tensor(t): t=torch.full((len(x),),float(t),dtype=x.dtype,device=x.device)
        plane=t.reshape(-1,1,1,1).expand(len(x),1,32,32)
        return self.net(torch.cat([image,plane],1)).flatten(1)

def load_base(): return FrozenBridge(dtype=torch.float32,refined=True)

def ref_map(base,x,k,stage):
    return x+H*base.drift(x,float(stage)+k*H,stage)

@torch.no_grad()
def rollout(base,control,x0,noise,stage,shift=None,store=True):
    """x0[B,D], noise[B,G,K,D]. Final map is common and has no control/noise."""
    b,g,k,d=noise.shape
    assert k==K and d==1024
    x=x0[:,None].expand(b,g,d).reshape(b*g,d).clone()
    states=[x.clone()] if store else None
    controls=[]
    for j in range(K):
        u=torch.zeros_like(x) if control is None else control(x,j*H)
        e=noise[:,:,j].reshape(b*g,d)
        if shift is not None: e=e+shift[:,:,j].reshape(b*g,d)
        x=ref_map(base,x,j,stage)+SD*(u+e)
        controls.append(u)
        if store: states.append(x.clone())
    x=ref_map(base,x,K,stage)
    if store:
        states.append(x.clone())
        paths=torch.stack(states,1).reshape(b,g,N+1,d)
    else: paths=None
    return paths,torch.stack(controls,1).reshape(b,g,K,d),x.reshape(b,g,d)

def loo(values):
    g=values.shape[1]
    return g/(g-1)*(values-values.mean(1,keepdim=True))

def future_sum(cost):
    return cost.flip(-1).cumsum(-1).flip(-1)-cost

def exploration_directions(b,g,generator):
    """Random smooth directions with unit pixel-space L2 norm, no goal signal."""
    coarse=torch.randn((b*g,1,4,4),generator=generator)
    direction=F.interpolate(coarse,size=(32,32),mode='bilinear',align_corners=False).flatten(1)
    direction=direction/direction.norm(dim=1,keepdim=True).clamp_min(1e-8)
    return direction.reshape(b,g,1,1024)

def ratio_log(noise,old,new):
    delta=new-old
    return (noise*delta).sum(-1)-0.5*delta.square().sum(-1)

def local_ram_target(base,states,times,noise,advantage,beta,stage,chunk=32):
    """Published local finite-step approximation, not exact discrete optimum."""
    result=[]
    for j in range(0,len(states),chunk):
        x=states[j:j+chunk].detach().requires_grad_(True)
        t=times[j:j+chunk]
        m=x+H*base.drift(x,stage+t[:,None],stage)
        vjp=torch.autograd.grad(m,x,noise[j:j+chunk])[0]
        result.append((vjp*advantage[j:j+chunk,None]/beta).detach())
    return torch.cat(result)

def adjoint_targets(base,paths,reward_model,task,beta,selected_times):
    """Current-state lean-adjoint AM; includes frozen deterministic final map."""
    from evaluators15 import smooth_reward
    b,g,_,d=paths.shape
    flat=paths.reshape(b*g,N+1,d)
    y=flat[:,-1].detach().requires_grad_(True)
    score=smooth_reward(denormalize(y),reward_model,task['target_label'],task['threshold'])
    a=torch.autograd.grad(score.sum()/beta,y)[0].detach()
    wanted=set(int(t) for t in selected_times)
    targets={}
    for k in range(N-1,-1,-1):
        x=flat[:,k].detach().requires_grad_(True)
        m=ref_map(base,x,k,int(task['stage']))
        a=torch.autograd.grad(m,x,a)[0].detach()
        if k in wanted: targets[k]=SD*a
    return torch.stack([targets[int(k)] for k in selected_times],1)

def tensor_state_hash(model):
    import hashlib
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
