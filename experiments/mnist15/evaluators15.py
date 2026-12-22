"""Frozen reward and independent feature evaluators for MNIST15."""
from __future__ import annotations
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent

class RewardCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))
        self.embed=nn.Linear(32*8*8,64)
        self.head=nn.Linear(64,10)
    def features(self,x): return F.relu(self.embed(self.conv(x).flatten(1)))
    def forward(self,x): return self.head(self.features(x))

class EvalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(1,16,5,padding=2),nn.SiLU(),
            nn.Conv2d(16,24,3,stride=2,padding=1),nn.SiLU(),
            nn.Conv2d(24,32,3,stride=2,padding=1),nn.SiLU(),nn.AvgPool2d(2))
        self.embed=nn.Linear(32*4*4,64)
        self.head=nn.Linear(64,10)
    def features(self,x): return torch.tanh(self.embed(self.conv(x).flatten(1)))
    def forward(self,x): return self.head(self.features(x))

def load_evaluators():
    out=[]
    for name,cls in [('reward',RewardCNN),('independent',EvalCNN)]:
        model=cls();saved=torch.load(ROOT/'models'/f'eval_{name}.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(saved['state_dict']);model.eval().requires_grad_(False);out.append(model)
    return tuple(out)

def load_feature_stats():
    return torch.load(ROOT/'models/eval_feature_stats.pt',map_location='cpu',weights_only=True)

def mean_ink(x): return x.flatten(1).mean(1)

@torch.no_grad()
def hard_reward(images,reward_model,target_label,threshold):
    return ((reward_model(images).argmax(1)==int(target_label)) & (mean_ink(images)>=float(threshold))).to(images.dtype)

def smooth_reward(images,reward_model,target_label,threshold,width=.015):
    """Privileged smooth proxy; intentionally a different oracle from hard reward."""
    return reward_model(images).softmax(1)[:,int(target_label)]*torch.sigmoid((mean_ink(images)-float(threshold))/float(width))

@torch.no_grad()
def image_statistics(images,reward_model,eval_model,target_label,threshold):
    rp=reward_model(images).softmax(1);ep=eval_model(images).softmax(1)
    ink=mean_ink(images);target=int(target_label)
    return dict(reward=((rp.argmax(1)==target)&(ink>=threshold)).float(),
                reward_class=(rp.argmax(1)==target).float(),
                independent_class=(ep.argmax(1)==target).float(),
                independent_success=((ep.argmax(1)==target)&(ink>=threshold)).float(),
                attribute=(ink>=threshold).float(),ink=ink,
                independent_confidence=ep[:,target],features=eval_model.features(images))

def standardized_features(features,stats): return (features-stats['mean'])/stats['std']

def feature_sw1(features,reference,stats):
    # Empirical 1D W1 via equal quantiles, equal weighting of directions.
    f=standardized_features(features,stats)@stats['projections']
    r=standardized_features(reference,stats)@stats['projections']
    q=torch.linspace(0,1,max(len(f),len(r)),device=f.device)
    return torch.mean(torch.abs(torch.quantile(f,q,dim=0)-torch.quantile(r,q,dim=0))).item()
