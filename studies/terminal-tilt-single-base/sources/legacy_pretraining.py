import torch, math, time, json, argparse
from torch import nn
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance
N=40; dt=1/N; sigma=.75; B=24; G=8; beta=.3; rad=.42; std=.19; length_coef=.12; hit_coef=1.35
SRC=torch.tensor([[-2.6,-1.2],[-1.4,-1.2],[-2.6,1.2],[-1.4,1.2]]); TGT=torch.tensor([[1.4,-1.2],[2.6,-1.2],[1.4,1.2],[2.6,1.2]])
MAPS={'zigzag': [[-.8,-1.35,-.48,.24],[.48,-.24,.8,1.35]], 'u_trap': [[-.10,-.85,.22,.85],[-.95,-.85,.22,-.58],[-.95,.58,.22,.85]]}
ROOT=Path(__file__).parent
class Net(nn.Module):
 def __init__(self,w,zero=False,bridge=False):
  super().__init__(); self.net=nn.Sequential(nn.Linear(3,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,2)); self.bridge=bridge
  if zero: nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
 def forward(self,x,t):
  y=self.net(torch.cat([x,t],-1)); return y/(1-t+.08) if self.bridge else y

def sample(n,centers): return centers[torch.randint(len(centers),(n,))]+std*torch.randn(n,2)
@torch.no_grad()
def endpoint(x,f):
 for n in range(N):
  t=torch.full_like(x[:,:1],n*dt); x=x+dt*f(x,t)+sigma*math.sqrt(dt)*torch.randn_like(x)
 return x

def fit(f,opt,x0,x1,steps):
 for i in range(steps):
  idx=torch.randint(len(x0),(256,)); a=x0[idx]; b=x1[idx]; t=torch.rand(256,1); x=(1-t)*a+t*b+sigma*torch.sqrt(t*(1-t))*torch.randn_like(a); loss=(f(x,t)*(1-t)-(b-x)).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
 return float(loss.detach())

def pretrain(stages,steps):
 torch.manual_seed(2026); f=Net(128,bridge=True); r=Net(128,bridge=True); fo=torch.optim.Adam(f.parameters(),lr=.001); ro=torch.optim.Adam(r.parameters(),lr=.001); K=4096; a=sample(K,SRC); b=sample(K,TGT); trace=[]; tic=time.perf_counter()
 rng=np.random.default_rng(42); dirs=rng.normal(size=(24,2)); dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
 for i in range(stages):
  lf=fit(f,fo,a,b,steps); a=sample(K,SRC); b=endpoint(a,f); lr=fit(r,ro,b,a,steps); b=sample(K,TGT); a=endpoint(b,r)
  y=endpoint(sample(2048,SRC),f); ref=sample(2048,TGT); sw=float(np.mean([wasserstein_distance(y.numpy()@d,ref.numpy()@d) for d in dirs])); rev=endpoint(sample(2048,TGT),r); refrev=sample(2048,SRC); swrev=float(np.mean([wasserstein_distance(rev.numpy()@d,refrev.numpy()@d) for d in dirs])); m=dict(stage=i+1,forward_loss=lf,backward_loss=lr,SW1=sw,reverse_SW1=swrev,upper=float((y[:,1]>0).float().mean()),target_region=float((torch.cdist(y,TGT).amin(1)<rad).float().mean())); trace.append(m); print('PRE',m,flush=True)
 torch.save({'f':f.state_dict(),'r':r.state_dict()},ROOT/'base.pt'); (ROOT/'pre.json').write_text(json.dumps({'stages':stages,'steps_per_direction':steps,'seconds':time.perf_counter()-tic,'trace':trace},indent=2))

def load():
 p=torch.load(ROOT/'base.pt',weights_only=True); f=Net(128,bridge=True); r=Net(128,bridge=True); f.load_state_dict(p['f']); r.load_state_dict(p['r']); f.requires_grad_(False); r.requires_grad_(False); return f,r

def collide(x,y,rect):
 lo=rect[:,:2]; hi=rect[:,2:]; x=x[...,None,:]; d=y[...,None,:]-x; stationary=d.abs()<1e-10; outside=stationary&((x<lo)|(x>hi)); safe=torch.where(stationary,1.,d); a=(lo-x)/safe; b=(hi-x)/safe; enter=torch.where(stationary,-torch.inf,torch.minimum(a,b)).amax(-1).clamp_min(0); exit=torch.where(stationary,torch.inf,torch.maximum(a,b)).amin(-1).clamp_max(1); return ((~outside.any(-1))&(enter<=exit)).any(-1)

def hard_reward(path,rect):
 x,y=path[:,:-1],path[:,1:]; hits=collide(x,y,rect); length=(y-x).norm(dim=-1); success=(torch.cdist(path[:,-1],TGT).amin(1)<rad); r=-hit_coef*hits.float()-length_coef*length; r[:,-1]+=3*success.float(); return r,hits,success,length

def soft_reward(path,rect,k):
 x,y=path[:,:-1],path[:,1:]; q=x[:,:,None,:]+(y-x)[:,:,None,:]*torch.linspace(0,1,5)[None,None,:,None]; d=(q[:,:,:,None,:]-(rect[:,:2]+rect[:,2:])/2).abs()-(rect[:,2:]-rect[:,:2])/2
 sd=d.amax(-1).amin((-1,-2)); occupancy=torch.sigmoid(-k*sd); goal_dist=(path[:,-1,None,:]-TGT).square().sum(-1).add(1e-8).sqrt().amin(-1); terminal=3*torch.sigmoid(k*(rad-goal_dist)); return -hit_coef*occupancy.sum(1)-length_coef*(y-x).square().sum(-1).add(1e-8).sqrt().sum(1)+terminal

@torch.no_grad()
def rollout(f,c,x,depth,noise):
 b,g= noise.shape[:2]; state=x[:,None,:].expand(-1,g,-1).clone(); paths=[]; us=[]; masks=[]; lanes=torch.arange(g)[None,:]
 for n in range(N):
  state=torch.where((depth==n)[:,None,None],state[:,:1,:],state)
  active=(n>=depth[:,None])|(lanes==0); idx=active.flatten().nonzero().flatten(); z=state.reshape(-1,2)[idx]; t=torch.full_like(z[:,:1],n*dt); u=torch.zeros_like(z) if c is None else c(z,t); nxt=z+dt*(f(z,t)+sigma*u)+sigma*math.sqrt(dt)*noise[:,:,n].reshape(-1,2)[idx]; paths.append(state.clone()); uv=torch.zeros_like(state).reshape(-1,2); uv[idx]=u; us.append(uv.reshape(b,g,2)); masks.append(active); state=state.clone().reshape(-1,2); state[idx]=nxt; state=state.reshape(b,g,2)
 p=torch.stack(paths+[state],2); tt=torch.arange(N+1)[None,None,:,None]; p=torch.where(tt<depth[:,None,None,None],p[:,:1],p); return p,torch.stack(us,2),torch.stack(masks,2)

@torch.no_grad()
def serial(f,c,x,d,noise):
 outs=[]
 for k in sorted(d.unique().tolist()):
  idx=(d==k).nonzero().flatten(); outs.append((idx,rollout(f,c,x[idx],d[idx],noise[idx])))
 return tuple(torch.cat([v[1][j] for v in outs],0)[torch.cat([v[0] for v in outs]).argsort()] for j in range(3))

def bench(f):
 torch.manual_seed(123); c=Net(64,zero=True); x=sample(B,SRC); d=torch.tensor([0]*12+[8]*6+[16]*6); noise=torch.randn(B,G,N,2); a=rollout(f,c,x,d,noise); b=serial(f,c,x,d,noise); assert torch.allclose(a[0],b[0],atol=2e-6) and torch.equal(a[2],b[2]); data={}
 for name,fn in [('serial',serial),('vector',rollout),('vector',rollout),('serial',serial)]:
  t=time.perf_counter()
  for i in range(40): fn(f,c,x,d,noise)
  data.setdefault(name,[]).append((time.perf_counter()-t)/40)
 (ROOT/'bench.json').write_text(json.dumps(data,indent=2)); print('BENCH',data,flush=True)

def suffix(v): return v.flip(-1).cumsum(-1).flip(-1)

def adj_target(f,path,rect,k,term=None):
 pp=path.detach().requires_grad_(True); R=soft_reward(pp,rect,k) if term is None else term(pp); grad=torch.autograd.grad(R.sum(),pp)[0]/beta; z=path[:,:-1].detach().reshape(-1,2).requires_grad_(True); t=torch.arange(N).repeat(len(path)).reshape(-1,1)*dt; b=f(z,t); jac=torch.stack([torch.autograd.grad(b[:,j].sum(),z,retain_graph=j==0)[0] for j in range(2)],1).reshape(len(path),N,2,2); a=grad[:,-1]; targets=[]
 with torch.no_grad():
  for n in reversed(range(N)):
   targets.append(sigma*a); a=grad[:,n]+a+dt*torch.bmm(jac[:,n].transpose(1,2),a.unsqueeze(-1)).squeeze(-1)
 return torch.stack(targets[::-1],1)

@torch.no_grad()
def evaluate(f,c,rect,n=2048,save=False):
 state=torch.random.get_rng_state(); torch.manual_seed(791); x=sample(n//G,SRC); d=torch.zeros(len(x),dtype=torch.long); p,u,_=rollout(f,c,x,d,torch.randn(len(x),G,N,2)); p=p.reshape(-1,N+1,2); u=u.reshape(-1,N,2); r,h,goal,L=hard_reward(p,rect); safe=~h.any(1); suc=safe&goal; kl=.5*dt*u.square().sum((1,2)); R=r.sum(1); met=dict(success=float(suc.float().mean()),goal=float(goal.float().mean()),collision=float((~safe).float().mean()),reward=float(R.mean()),KL=float(kl.mean()),J=float((R-beta*kl).mean()),length=float(L.sum(1)[suc].mean()) if suc.any() else None,upper=float((p[:,-1,1]>0).float().mean())); torch.random.set_rng_state(state); return (met,p[:256],suc[:256]) if save else met

def train(f,mapname,method,seed,budget,lr):
 torch.manual_seed(seed); rect=torch.tensor(MAPS[mapname]); c=Net(64,zero=True); opt=torch.optim.Adam(c.parameters(),lr=lr); steps=it=updates=0; trace=[]; start=time.perf_counter(); initial=evaluate(f,c,rect); trace.append(dict(steps=0,**initial)); next_eval=budget//3
 while steps<budget:
  x=sample(B,SRC); depth=torch.tensor([0]*12+[8]*6+[16]*6) if method=='branch' else torch.zeros(B,dtype=torch.long); noise=torch.randn(B,G,N,2); p,u,active=rollout(f,c,x,depth,noise); steps+=int(active.sum()); it+=1; path=p.reshape(-1,N+1,2); z=path[:,:-1]; t=torch.arange(N).repeat(B*G).reshape(-1,1)*dt; zz=z.reshape(-1,2); old=u.reshape(-1,2); costs=.5*dt*u.square().sum(-1); r,*_=hard_reward(path,rect); r=r.reshape(B,G,N); mask=torch.arange(N)[None,None,:]>=depth[:,None,None]; w=(1/(.5+.25*(torch.arange(N)>=8)+.25*(torch.arange(N)>=16))) if method=='branch' else torch.ones(N); weights=(mask*w).expand(B,G,N).reshape(-1)
  if method.startswith('am'):
   target=adj_target(f,path,rect,float(method[2:])).reshape(-1,2)
  else:
   v=suffix(r)-beta*(suffix(costs)-costs); A=((v-v.mean(1,keepdim=True))*G/(G-1)).reshape(-1)
  for _ in range(2):
   new=c(zz,t)
   if method.startswith('am'): loss=(new-target).square().sum(-1).mean()
   else:
    shift=math.sqrt(dt)*(new-old); ratio=(noise.reshape(-1,2).mul(shift).sum(-1)-.5*shift.square().sum(-1)).exp(); pg=torch.minimum(ratio*A,ratio.clamp(.8,1.2)*A); loss=(weights*(-pg+beta*.5*dt*new.square().sum(-1))).mean()
   opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(c.parameters(),1.); opt.step(); updates+=1
  if steps>=next_eval or steps>=budget:
   m=evaluate(f,c,rect); trace.append(dict(steps=steps,**m)); next_eval+=budget//3; print(mapname,method,seed,steps,m,flush=True)
 elapsed=time.perf_counter()-start; m,p,suc=evaluate(f,c,rect,save=True); m.update(seconds=elapsed,steps=steps,updates=updates,iterations=it); tag=f'{mapname}_{method}_{seed}'; out=ROOT/'results'; out.mkdir(exist_ok=True); torch.save(c.state_dict(),out/f'{tag}.pt'); torch.save({'path':p,'success':suc},out/f'{tag}_paths.pt'); (out/f'{tag}.json').write_text(json.dumps(dict(map=mapname,method=method,seed=seed,lr=lr,budget=budget,baseline=initial,metrics=m,trace=trace),indent=2)); print('DONE',tag,m,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--pre',action='store_true'); p.add_argument('--stages',type=int,default=20); p.add_argument('--presteps',type=int,default=250); p.add_argument('--bench',action='store_true'); p.add_argument('--maps',nargs='+',default=list(MAPS)); p.add_argument('--methods',nargs='+',default=['rtg','branch','am5']); p.add_argument('--seed',type=int,default=42); p.add_argument('--budget',type=int,default=600000); p.add_argument('--lr',type=float,default=.001); p.add_argument('--groups',type=int,default=24); a=p.parse_args(); B=a.groups; torch.set_num_threads(1)
 if a.pre: pretrain(a.stages,a.presteps)
 else:
  f,r=load()
  if a.bench: bench(f)
  else:
   for mp in a.maps:
    for method in a.methods:
     if not (ROOT/'results'/f'{mp}_{method}_{a.seed}.json').exists(): train(f,mp,method,a.seed,a.budget,a.lr)
