"""CPU-safe adapter for the public 1→7→9 SB Flow reproduction.
Source: https://github.com/1257813194/Schrodinger-Bridge-Flow-PyTorch
Original weights are unmodified. See README for the upstream discretization caveat.
"""
from pathlib import Path
import math
import torch
from upstream.sb.networks import SimpleUNet, scale_model_muti

ROOT = Path(__file__).resolve().parent

class StageEmbedding(scale_model_muti):
    def forward(self, t, stage):
        stage = torch.full_like(t, float(stage))
        return self.fc2(torch.nn.functional.leaky_relu(self.fc1(torch.cat([t, stage], dim=1))))

class FrozenBridge(torch.nn.Module):
    def __init__(self, dtype=torch.float32, refined=True):
        super().__init__()
        base = torch.load(ROOT/'weights/backbone_end.pt', map_location='cpu', weights_only=True)
        refined_state = torch.load(ROOT/'weights/finetuning_end.pt', map_location='cpu', weights_only=True) if refined else None
        self.forward_net = SimpleUNet(); self.backward_net = SimpleUNet()
        self.forward_time = StageEmbedding(output_size=32); self.backward_time = StageEmbedding(output_size=32)
        self.forward_net.load_state_dict(refined_state['v_fore_copy'] if refined else base['v_fore'])
        # Upstream finetuning_load erroneously loads the forward state into the backward network.
        self.backward_net.load_state_dict(refined_state['v_back_copy'] if refined else base['v_back'])
        self.forward_time.load_state_dict(base['scale_m_fore']); self.backward_time.load_state_dict(base['scale_m_back'])
        self.to(dtype=dtype).eval().requires_grad_(False)

    def drift(self, x, t, stage, backward=False):
        if not torch.is_tensor(t): t = torch.full((len(x),1), float(t), dtype=x.dtype, device=x.device)
        elif t.ndim == 1: t = t[:,None]
        if backward: return self.backward_net(x, self.backward_time(t, stage))
        return self.forward_net(x, self.forward_time(t, stage))

    @torch.no_grad()
    def rollout(self, x, stage=0, backward=False, steps=30, eps=10., noise_mode='upstream', generator=None):
        """One leg only. Upstream noise SD=sqrt(eps)*dt; standard Euler SD=sqrt(eps*dt).
        Do not silently describe these as the same SB. Last step is deterministic in upstream.
        """
        if stage not in (0,1): raise ValueError('stage 0: 1↔7; stage 1: 7↔9')
        if noise_mode not in ('upstream','euler'): raise ValueError(noise_mode)
        dt=1/steps; x=x.to(next(self.parameters()).dtype); states=[x]
        std=math.sqrt(eps)*dt if noise_mode=='upstream' else math.sqrt(eps*dt)
        for k in range(steps):
            t=stage+1-k*dt if backward else stage+k*dt
            x=x+self.drift(x,t,stage,backward)*dt
            if k<steps-1:
                x=x+std*torch.randn(x.shape,dtype=x.dtype,device=x.device,generator=generator)
            states.append(x)
        return torch.stack(states,dim=1)

def load_scaler():
    return torch.load(ROOT/'weights/scaler.pt',map_location='cpu',weights_only=True)

def normalize(x, scaler=None):
    s=load_scaler() if scaler is None else scaler
    return x.reshape(-1,1024).to(torch.float32)*s['scale']+s['offset']

def denormalize(x, scaler=None):
    s=load_scaler() if scaler is None else scaler
    return ((x-s['offset'])/s['scale']).reshape(-1,1,32,32).clamp(0,1)
