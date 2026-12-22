"""Regenerate an illustrative paired rollout from archived base/controller weights."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import torch
from bridge_grpo import load_base, Net, source, generator, rollout, hard_reward

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
base = load_base('401')
controller = Net(64, zero=True)
checkpoint = torch.load(ROOT / 'checkpoints/controllers/bridge14_ea_anneal_base401_seed201.pt', map_location='cpu', weights_only=True)
controller.load_state_dict(checkpoint['control'])
controller.eval()
rng = generator(20261222)
starts, ids = source(128, rng)
noise = torch.randn(128, 1, 40, 2, generator=rng)
before, _ = rollout(base, None, starts, noise)
after, _ = rollout(base, controller, starts, noise)
paths = [before[:, 0].numpy(), after[:, 0].numpy()]
counts = [int((hard_reward(x[:, 0, -1]) == 0).sum()) for x in (before, after)]
colors = ['#7aa6c2', '#516c97', '#e4a95c', '#ba6b7c']
fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.5), sharex=True, sharey=True, facecolor='#fafafa')
fig.subplots_adjust(top=.80, bottom=.15, wspace=.10)
fig.suptitle('Black-box fine-tuning of a diffusion bridge', fontsize=15, fontweight='bold', y=.97)
fig.text(.5, .89, 'Paired rollout from archived Bridge14 checkpoints • same inputs and Brownian noise', ha='center', fontsize=9, color='#4c5967')
fig.text(.5, .035, 'Illustrative regeneration • 128 samples • terminal reward only • not the study-wide metric', ha='center', fontsize=8, color='#4c5967')
lo = min(float(p.min()) for p in paths)-.2; hi = max(float(p.max()) for p in paths)+.2
for ax, title in zip(axs, ['Frozen DSBM', 'EA→GRPO controller']):
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlim(lo, hi); ax.set_ylim(lo,hi); ax.set_aspect('equal')
    ax.axhspan(0, hi, color='#d7eadb', alpha=.50); ax.axhline(0, color='#9aa5a0', lw=.7)
    ax.set_xlabel('x'); ax.grid(alpha=.12); ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('y')
sc = [ax.scatter(p[:,0,0], p[:,0,1], c=[colors[int(i)] for i in ids], s=10, alpha=.72, linewidths=0) for ax,p in zip(axs,paths)]
labels = [ax.text(.03,.94,'',transform=ax.transAxes,va='top',fontsize=8,color='#344454') for ax in axs]

def frame(k):
    step = min(40, k*2)
    for dots,p,label,n in zip(sc,paths,labels,counts):
        dots.set_offsets(p[:,step]); label.set_text(f't = {step/40:.2f}' + (f' | accepted: {n}/128' if step==40 else ''))
    return [*sc,*labels]

out = ROOT/'figures/assets/bridge14_paired_rollout.gif'
anim = FuncAnimation(fig, frame, frames=range(26), interval=110, blit=True)
anim.save(out, writer=PillowWriter(fps=9), dpi=100)
plt.close(fig)
print(f'Paired rollout GIF: {out.name}. Accepted {counts[0]}/128 → {counts[1]}/128.')
