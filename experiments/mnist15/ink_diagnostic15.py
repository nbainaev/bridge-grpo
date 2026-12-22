"""Frozen conditional-attribute spread; no training or hard reward queries."""
import json,time,math
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import core15 as c
from data15 import load_data
ROOT=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(1);task=json.loads((ROOT/'task_config.json').read_text());base=c.load_base().eval().requires_grad_(False)
    pixels,labels,ids=load_data('val');mask=labels==1;pixels=pixels[mask];ids=ids[mask]
    rng=torch.Generator().manual_seed(16110);rows=torch.randperm(len(pixels),generator=rng)[:16]
    noise_rng=torch.Generator().manual_seed(16111);values=[];wall=time.perf_counter();cpu=time.process_time()
    for sub in rows.split(4):
        z=torch.randn(len(sub),8,c.K,1024,generator=noise_rng)
        _,_,y=c.rollout(base,None,c.normalize(pixels[sub]),z,0,store=False)
        ink=c.denormalize(y.reshape(-1,1024)).flatten(1).mean(1).reshape(len(sub),8)
        values.append(ink)
    a=torch.cat(values).numpy();mean=a.mean(1);sd=a.std(1,ddof=1)
    record=dict(groups=16,paths_per_group=8,source_split='validation',source_original_indices=ids[rows].tolist(),
        hard_reward_queries=0,attribute_evaluations=128,optimizer_updates=0,base_forward_examples=128*30,
        purpose='Measure conditional attribute variance; generated attributes never enter any optimizer or tuning choice.',
        within_source_sd_median=float(np.median(sd)),within_source_sd_mean=float(sd.mean()),
        between_source_means_sd=float(mean.std(ddof=1)),threshold=task['threshold'],
        groups_below_threshold_by_more_than_three_sample_sd=int((mean+3*sd<task['threshold']).sum()),
        mean_by_source=mean.tolist(),sample_sd_by_source=sd.tolist(),
        wall_seconds=time.perf_counter()-wall,cpu_seconds=time.process_time()-cpu,
        caveat='Eight paths per source give noisy conditional-variance estimates. Three sample SD is descriptive, not a Gaussian tail probability or impossibility proof. This is an extra exploratory validation diagnostic, no test selection.')
    (ROOT/'results/ink_variation.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
    order=np.argsort(mean);fig,ax=plt.subplots(figsize=(10,5))
    ax.errorbar(np.arange(16),mean[order],yerr=sd[order],fmt='o',capsize=3,color='#4379ad',label='Frozen mean ± within-source sample SD (8 paths)')
    ax.axhline(task['threshold'],color='#b73514',ls='--',label='Fixed terminal attribute threshold')
    ax.set_xlabel('Validation source, sorted by frozen mean intensity');ax.set_ylabel('Mean pixel intensity')
    ax.set_title('Conditional noise variation versus variation between source images')
    ax.grid(alpha=.2);ax.legend(fontsize=9);ax.spines[['top','right']].set_visible(False)
    fig.text(.5,.015,'16 fixed validation sources × 8 frozen paths. Bars are sample SD, not confidence intervals. No hard-reward calls or optimization.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(ROOT/'ink_variation15.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
