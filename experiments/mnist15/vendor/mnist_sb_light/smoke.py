from pathlib import Path
import argparse, time, json
import torch
from torchvision import datasets, transforms
from torchvision.utils import save_image
from bridge_cpu import FrozenBridge, normalize, denormalize

p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--build-scaler',action='store_true');a=p.parse_args()
torch.set_num_threads(2)
tr=transforms.Compose([transforms.Resize((32,32)),transforms.ToTensor()])
if a.build_scaler:
    train=datasets.MNIST(a.data,train=True,transform=tr,download=False)
    selected=torch.where(torch.isin(train.targets,torch.tensor([1,7,9])))[0]
    pixels=torch.stack([train[int(i)][0].reshape(-1) for i in selected])
    lo=pixels.amin(0); hi=pixels.amax(0); rng=(hi-lo); rng[rng==0]=1
    scale=20/rng; offset=-10-lo*scale
    torch.save({'scale':scale,'offset':offset,'min':lo,'max':hi},Path('weights/scaler.pt'))
test=datasets.MNIST(a.data,train=False,transform=tr,download=False)
model=FrozenBridge()
rng=torch.Generator().manual_seed(411)
rows=[]; summary={}
for stage, label in [(0,1),(1,7)]:
    ix=torch.where(test.targets==label)[0][:8]; x=torch.stack([test[int(i)][0] for i in ix]); z=normalize(x)
    start=time.perf_counter(); path=model.rollout(z,stage=stage,generator=rng); elapsed=time.perf_counter()-start
    assert path.shape==(8,31,1024) and torch.isfinite(path).all(); y=denormalize(path[:,-1]); rows += [x,y]
    summary[f'{label}_to_{[7,9][stage]}']={'n':8,'seconds':elapsed,'shape':list(path.shape),'finite':True}
    # standard EM noise is diagnostic, not equivalent to the original sampler.
    diag=model.rollout(z,stage=stage,noise_mode='euler',generator=rng); assert torch.isfinite(diag).all(); rows.append(denormalize(diag[:,-1]));
back=model.rollout(normalize(torch.stack([test[int(i)][0] for i in torch.where(test.targets==9)[0][:8]])),stage=1,backward=True,generator=rng);assert torch.isfinite(back).all()
save_image(torch.cat(rows), 'smoke_grid.png', nrow=8, pad_value=.5)
summary['params_per_direction']=sum(p.numel() for p in list(model.forward_net.parameters())+list(model.forward_time.parameters())); summary['backward_finite']=True
print(json.dumps(summary,indent=2));Path('smoke_result.json').write_text(json.dumps(summary,indent=2)+'\n')
