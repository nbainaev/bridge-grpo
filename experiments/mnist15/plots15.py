"""Additional unclipped detail plots for the six black-box methods."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analyze15 import NAMES,COLORS,load_runs
ROOT=Path(__file__).resolve().parent
METHODS=['grpo','ea_grpo','ea_anneal','dpok','flow_grpo','ram_local']

def main():
    validated,_=load_runs(SimpleNamespace(expected_batches=60,paths_per_batch=32,allow_partial=False))
    runs={m:list(validated[m].values()) for m in METHODS}
    fig,axes=plt.subplots(2,2,figsize=(12,8.5))
    for ax,metric,title in zip(axes.flat,['reward','independent_success','sw1_real_subtype','kl'],
        ['Terminal hard reward','Independent class + attribute','Feature SW1 to real subtype','Path KL to frozen base']):
        for m in METHODS:
            rows=[r for r in runs[m] if r['status']=='completed']
            if rows:
                x=np.array([p['queries'] for p in rows[0]['trace']]);y=np.array([[p['metrics'][metric] for p in r['trace']] for r in rows])
                assert all(np.array_equal(x,[p['queries'] for p in r['trace']]) for r in rows),(m,'misaligned curve grids')
                ax.plot(x,y.mean(0),color=COLORS[m],label=NAMES[m],lw=2)
                ax.fill_between(x,y.min(0),y.max(0),color=COLORS[m],alpha=.10)
            for r in runs[m]:
                if r['status']=='failed' and r.get('trace'):
                    x=[p['queries'] for p in r['trace']];y=[p['metrics'][metric] for p in r['trace']]
                    ax.plot(x,y,':',color=COLORS[m]);ax.plot(x[-1],y[-1],'x',color=COLORS[m])
        ax.set_title(title);ax.set_xlabel('Training terminal evaluations');ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        if metric in ('reward','independent_success','kl'):
            lo,hi=ax.get_ylim();ax.set_ylim(min(0,lo),hi)
    handles=[Line2D([0],[0],color=COLORS[m],lw=2,label=f"{NAMES[m]} [{sum(r['status']=='completed' for r in runs[m])}/3; failed {sum(r['status']=='failed' for r in runs[m])}]") for m in METHODS]
    fig.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.5,.945),frameon=False)
    fig.suptitle('Black-box detail: all finite seeds retained, adaptive vertical scales',y=.99,fontsize=15)
    fig.text(.5,.015,'Mean and observed seed min–max; three controllers at one fixed base. No confidence-band interpretation.\n'
       'All recorded finite evaluation points retained; partial failed curves are dotted with ×. Curve samples128; separate final samples384.\n'
       'The separate full-scale learning15.png includes privileged AM and real-target matching.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.88));fig.savefig(ROOT/'learning_rl15.png',dpi=180);plt.close(fig)

if __name__=='__main__':main()
