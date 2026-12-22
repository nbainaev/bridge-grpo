"""Independent 2-D DSBM pretraining for bridge14, no downstream RL.

Alternating forward/backward Brownian-bridge Markovian projections follow
archived model family. Target data are available at PRETRAINING only.
Validation endpoint SW1 selects a checkpoint; downstream reward is absent.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parent
N=40; DT=1/N; SIGMA=.75; STD=.19
SOURCE=torch.tensor([[-2.6,-1.2],[-1.4,-1.2],[-2.6,1.2],[-1.4,1.2]])
TARGET=torch.tensor([[1.4,-1.2],[2.6,-1.2],[1.4,1.2],[2.6,1.2]])

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(3,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,2))
    def forward(self,x,t):
        return self.net(torch.cat([x,t],-1))/(1-t+.08)

def rng(seed):
    return torch.Generator(device='cpu').manual_seed(int(seed))

def sample(n,centers,g,balanced=True):
    ids=torch.arange(n)%4 if balanced else torch.randint(4,(n,),generator=g)
    if balanced: ids=ids[torch.randperm(n,generator=g)]
    return centers[ids]+STD*torch.randn(n,2,generator=g),ids

@torch.no_grad()
def endpoint(x,model,g,chunk=2048):
    out=[]
    for lo in range(0,len(x),chunk):
        z=x[lo:lo+chunk].clone()
        for k in range(N):
            t=torch.full((len(z),1),k*DT)
            z=z+DT*model(z,t)+SIGMA*math.sqrt(DT)*torch.randn(z.shape,generator=g)
        out.append(z)
    return torch.cat(out)

def fit(model,opt,a,b,steps,g,batch=256):
    losses=[]
    for _ in range(steps):
        ids=torch.randint(len(a),(batch,),generator=g)
        x0,x1=a[ids],b[ids]; t=torch.rand(batch,1,generator=g)
        x=(1-t)*x0+t*x1+SIGMA*torch.sqrt(t*(1-t))*torch.randn(x0.shape,generator=g)
        loss=(model(x,t)*(1-t)-(x1-x)).square().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses[-min(100,steps):]))

def sw1(x,y):
    dirs=np.random.default_rng(8642).normal(size=(32,2)); dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
    x=x.numpy(); y=y.numpy()
    return float(np.mean([wasserstein_distance(x@d,y@d) for d in dirs]))

@torch.no_grad()
def evaluate(forward,backward,n=4096,seed=24680):
    g=rng(seed); x,ids=sample(n,SOURCE,g,balanced=False); y=endpoint(x,forward,g)
    ref,_=sample(n,TARGET,g,balanced=False); xrev,_=sample(n,TARGET,g,balanced=False)
    rev=endpoint(xrev,backward,g); refrev,_=sample(n,SOURCE,g,balanced=False)
    modes=torch.cdist(y,TARGET).argmin(1); reverse_modes=torch.cdist(rev,SOURCE).argmin(1)
    coupling=np.zeros((4,4))
    for i in range(4):
        for j in range(4): coupling[i,j]=float(((ids==i)&(modes==j)).float().mean())
    m={'n':n,'seed':seed,'forward_SW1':sw1(y,ref),'reverse_SW1':sw1(rev,refrev),
       'forward_mode_mass':torch.bincount(modes,minlength=4).float().div(n).tolist(),
       'reverse_mode_mass':torch.bincount(reverse_modes,minlength=4).float().div(n).tolist(),
       'upper':float((y[:,1]>0).float().mean()),
       'target_radius_042':float((torch.cdist(y,TARGET).amin(1)<.42).float().mean()),
       'source_to_target_mass':coupling.tolist(),
       'upper_given_source_mode':[float((y[ids==i,1]>0).float().mean()) for i in range(4)]}
    m['selection_score']=(m['forward_SW1']+m['reverse_SW1'])/2
    return m

def train(seed,stages=30,steps=400,pool=8192,batch=256,valid_n=4096,test_n=32768):
    root=ROOT/f'seed{seed}'; root.mkdir(parents=True,exist_ok=True)
    cfg={'seed':seed,'stages':stages,'steps_per_direction':steps,'pool':pool,'batch':batch,
         'architecture_width':128,'n_euler_steps':N,'sigma':SIGMA,'component_std':STD,
         'training_endpoints':'balanced modes; within-mode Gaussian',
         'lr_initial':.001,'lr_final':.00025,'lr_schedule':'linear in last 10 stages',
         'validation_n':valid_n,'validation_seed':24680,'test_n':test_n,'test_seed':97531,
         'selection':'minimum mean forward/reverse validation SW1, stages>=10',
         'no_downstream_reward':True,'threads':1,'parameters_per_direction':17282}
    (root/'config.json').write_text(json.dumps(cfg,indent=2))
    torch.manual_seed(seed); g=rng(seed+100000); f,r=Net(),Net()
    fo=torch.optim.Adam(f.parameters(),lr=.001); ro=torch.optim.Adam(r.parameters(),lr=.001)
    a,_=sample(pool,SOURCE,g); b,_=sample(pool,TARGET,g)
    best=float('inf'); best_stage=None; trace=[]; start=time.perf_counter()
    for stage in range(1,stages+1):
        decay=max(0.,(stage-(stages-10))/10); lr=.001*(1-.75*decay)
        for opt in (fo,ro):
            for group in opt.param_groups: group['lr']=lr
        lf=fit(f,fo,a,b,steps,g,batch)
        a,_=sample(pool,SOURCE,g); b=endpoint(a,f,g)
        lr_loss=fit(r,ro,b,a,steps,g,batch)
        b,_=sample(pool,TARGET,g); a=endpoint(b,r,g)
        m=evaluate(f,r,valid_n)
        m.update(stage=stage,lr=lr,forward_loss=lf,backward_loss=lr_loss,elapsed_seconds=time.perf_counter()-start)
        trace.append(m)
        if stage>=min(10,stages) and m['selection_score']<best:
            best=m['selection_score']; best_stage=stage
            torch.save({'f':f.state_dict(),'r':r.state_dict()},root/'base.pt')
        (root/'trace.json').write_text(json.dumps(trace,indent=2))
        print(json.dumps({'seed':seed,**m}),flush=True)
    torch.save({'f':f.state_dict(),'r':r.state_dict()},root/'final.pt')
    selected=torch.load(root/'base.pt',weights_only=True)
    f.load_state_dict(selected['f']); r.load_state_dict(selected['r'])
    test=evaluate(f,r,test_n,97531)
    result={'config':cfg,'selected_stage':best_stage,'selected_validation_score':best,
            'seconds_total':time.perf_counter()-start,'test':test,'trace':trace,
            'base_sha256':hashlib.sha256((root/'base.pt').read_bytes()).hexdigest()}
    (root/'pretraining.json').write_text(json.dumps(result,indent=2))
    print('DONE',json.dumps({'seed':seed,'stage':best_stage,'seconds':result['seconds_total'],'test':test}),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,nargs='+',default=[401,402,403])
    p.add_argument('--stages',type=int,default=30); p.add_argument('--steps',type=int,default=400)
    p.add_argument('--pool',type=int,default=8192); p.add_argument('--valid-n',type=int,default=4096)
    p.add_argument('--test-n',type=int,default=32768)
    a=p.parse_args(); torch.set_num_threads(1); results=[]
    for s in a.seeds: results.append(train(s,a.stages,a.steps,a.pool,valid_n=a.valid_n,test_n=a.test_n))
    (ROOT/'summary.json').write_text(json.dumps([{k:v for k,v in x.items() if k!='trace'} for x in results],indent=2))
