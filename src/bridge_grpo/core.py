"""Gaussian-Euler SB sampler and conservative TSBM corrector.

Checkpoints: archived legacy DSBM and three independently trained DSBMs.
These are independent implementations, not original-author repository runs.
All task-reward calls are terminal. Brownian motion is only the SB reference.
"""
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2] / "studies" / "terminal-tilt-multi-base"
N = 40
DT = 1.0 / N
SIGMA = 0.75
SOURCE_STD = 0.19
SOURCE_CENTERS = torch.tensor([[-2.6,-1.2],[-1.4,-1.2],[-2.6,1.2],[-1.4,1.2]])

class Net(nn.Module):
    def __init__(self, width=64, zero=False, bridge=False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3,width),nn.SiLU(),nn.Linear(width,width),
                                 nn.SiLU(),nn.Linear(width,2))
        self.bridge = bridge
        if zero:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
    def forward(self, x, t):
        y = self.net(torch.cat((x,t),dim=-1))
        return y/(1-t+0.08) if self.bridge else y

def root_for(base_id='legacy'):
    return ROOT/'bases'/str(base_id)

def load_base(base_id='legacy'):
    state = torch.load(root_for(base_id)/'models/base.pt',map_location='cpu',weights_only=True)
    model = Net(128,bridge=True)
    model.load_state_dict(state['f'])
    return model.eval().requires_grad_(False)

def generator(seed):
    return torch.Generator(device='cpu').manual_seed(int(seed))

def source(n, rng):
    ids = torch.randint(4,(n,),generator=rng)
    x = SOURCE_CENTERS[ids] + SOURCE_STD*torch.randn(n,2,generator=rng)
    return x, ids

@torch.no_grad()
def hard_reward(y):
    """The only task interface available to black-box trainers."""
    return -5.0*(y[...,1] <= 0).float()

def smooth_reward(y, steepness=5.0):
    """Privileged comparator only: a different, differentiable task oracle."""
    return -5.0*torch.sigmoid(-steepness*y[...,1])

@torch.no_grad()
def rollout(base, ctrl, starts, noise, shift=None):
    """B sources, G independent paths each; optional drift shift in u units."""
    b,g,n,d = noise.shape
    assert n == N and d == 2 and starts.shape == (b,2)
    x = starts[:,None,:].expand(b,g,2).reshape(-1,2).clone()
    paths = [x.reshape(b,g,2)]
    controls = []
    for k in range(N):
        t = torch.full((len(x),1),k*DT)
        u = torch.zeros_like(x) if ctrl is None else ctrl(x,t)
        extra = 0.0 if shift is None else shift[:,:,k].reshape(-1,2)
        x = x + DT*(base(x,t)+SIGMA*(u+extra)) + SIGMA*math.sqrt(DT)*noise[:,:,k].reshape(-1,2)
        controls.append(u.reshape(b,g,2))
        paths.append(x.reshape(b,g,2))
    return torch.stack(paths,dim=2), torch.stack(controls,dim=2)

@torch.no_grad()
def sample_paths(base, ctrl, n, seed, chunk=2048):
    rng=generator(seed)
    paths, controls, ids = [], [], []
    for offset in range(0,n,chunk):
        size = min(chunk,n-offset)
        x, idx = source(size,rng)
        eps = torch.randn(size,1,N,2,generator=rng)
        p,u = rollout(base,ctrl,x,eps)
        paths.append(p[:,0]); controls.append(u[:,0]); ids.append(idx)
    return torch.cat(paths),torch.cat(controls),torch.cat(ids)

class Potential:
    """25 features: five polynomials + 20 softplus ridge functions.

    Calibration uses only generated outputs, with no target-mode positions.
    """
    def __init__(self, center, scale, ridge=1e-3):
        self.center=torch.as_tensor(center,dtype=torch.float32)
        self.scale=torch.as_tensor(scale,dtype=torch.float32).clamp_min(0.1)
        angles=torch.arange(4)*math.pi/4
        self.dirs=torch.stack((torch.cos(angles),torch.sin(angles)),1)
        self.knots=torch.tensor([-1.5,-0.75,0.0,0.75,1.5])
        self.ridge=float(ridge)
        self.dim=25
    def features(self,y):
        z=(y-self.center)/self.scale
        x,v=z[:,0],z[:,1]
        poly=torch.stack((x,v,0.5*x*x,x*v,0.5*v*v),1)
        q=(z@self.dirs.T)[:,:,None]-self.knots
        return torch.cat((poly,torch.nn.functional.softplus(2*q).reshape(-1,20)/2),1)
    def gradients(self,y):
        z=(y-self.center)/self.scale
        x,v=z[:,0],z[:,1]; o=torch.ones_like(x); a=torch.zeros_like(x)
        gx=torch.stack((o,a,x,v,a),1)
        gy=torch.stack((a,o,a,x,v),1)
        poly=torch.stack((gx,gy),1)
        q=(z@self.dirs.T)[:,:,None]-self.knots
        s=torch.sigmoid(2*q)
        ridge=torch.einsum('bak,ad->bdak',s,self.dirs).reshape(-1,2,20)
        return torch.cat((poly,ridge),2)/self.scale[None,:,None]
    @torch.no_grad()
    def fit_pairs(self,x,y):
        a=self.gradients(y).reshape(-1,self.dim).double()
        target=((x-y)/(SIGMA*SIGMA)).reshape(-1).double()
        lhs=a.T@a/len(x)+self.ridge*torch.eye(self.dim,dtype=torch.float64)
        coef=torch.linalg.solve(lhs,a.T@target/len(x)).float()
        mse=((self.gradients(y)@coef-(x-y)/SIGMA**2)**2).mean()
        return coef, float(mse)

def future_sum(cost):
    return cost.flip(-1).cumsum(-1).flip(-1)-cost

def loo(values):
    g=values.shape[1]
    return (values-values.mean(dim=1,keepdim=True))*g/(g-1)

def ram_local_target(base,states,times,eps,advantage,beta=1.0):
    """RAM Appendix C.6 Local in forward-time control coordinates.

    Finite-step approximation; not the main analytic-noising image RAM.
    LOO centering is an explicitly documented variance reduction.
    """
    z=states.detach().requires_grad_(True)
    mean_ref=z+DT*base(z,times)
    vjp=torch.autograd.grad((mean_ref*eps).sum(),z)[0]
    return (vjp*advantage[:,None]/(beta*math.sqrt(DT))).detach()

def adjoint_target(base,paths,potential,delta,steepness=5.0,beta=1.0):
    """Original lean-adjoint controller update, smooth reward oracle only."""
    batch=paths.shape[0]
    y=paths[:,-1].detach().requires_grad_(True)
    terminal=smooth_reward(y,steepness)/beta+potential.features(y)@delta
    a=torch.autograd.grad(terminal.sum(),y)[0].detach()
    z=paths[:,:-1].reshape(-1,2).detach().requires_grad_(True)
    t=(torch.arange(N)*DT).repeat(batch).reshape(-1,1)
    drift=base(z,t)
    jac=torch.stack([torch.autograd.grad(drift[:,j].sum(),z,retain_graph=j==0)[0]
                     for j in range(2)],1).reshape(batch,N,2,2).detach()
    out=[]
    for k in range(N-1,-1,-1):
        out.append(SIGMA*a)
        a=a+DT*torch.bmm(jac[:,k].transpose(1,2),a.unsqueeze(-1)).squeeze(-1)
    return torch.stack(out[::-1],1).detach()
