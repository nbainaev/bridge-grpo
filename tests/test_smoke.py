import torch
from bridge_grpo import Net, hard_reward, source, generator, rollout, load_base
def test_terminal_reward_is_nondifferentiable():
 x=torch.tensor([[0.,-1.],[0.,1.]],requires_grad=True); y=hard_reward(x); assert y.tolist()==[-5.,0.] and not y.requires_grad
def test_checkpoint_rollout():
 b=load_base("401"); x,_=source(2,generator(7)); e=torch.randn(2,1,40,2); p,_=rollout(b,Net(64,zero=True),x,e); assert p.shape==(2,1,41,2) and torch.isfinite(p).all()
