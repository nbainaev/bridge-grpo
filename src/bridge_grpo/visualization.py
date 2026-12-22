"""Regenerate repository figures from archived aggregate summaries."""
from pathlib import Path
import json
import matplotlib.pyplot as plt

def plot_bridge13(summary_path, output_path):
    d=json.loads(Path(summary_path).read_text()); names=[]; means=[]; lo=[]; hi=[]
    for key in d["methods_order"]:
        m=d["methods"][key]["metrics"]["auc_sw1_queries"]; names.append(key.replace("_","\n")); means.append(m["mean"]); lo.append(m["mean"]-m["ci95_low"]); hi.append(m["ci95_high"]-m["mean"])
    fig,ax=plt.subplots(figsize=(9,4.8)); ax.bar(range(len(names)),means,yerr=[lo,hi],capsize=3); ax.set_xticks(range(len(names)),names); ax.set_ylabel("Normalized SW1 AUC (lower is better)"); ax.set_title("Bridge13 · 95% Student-t intervals across controller seeds"); ax.grid(axis="y",alpha=.25); fig.tight_layout(); fig.savefig(output_path,dpi=180); plt.close(fig)

def plot_bridge14(summary_path, output_path):
    d=json.loads(Path(summary_path).read_text()); per=d["main"]["per_method"]; names=list(d["main"]["methods_order"]); vals=[]; low=[]; high=[]
    for name in names:
        a=per[name]["metrics"]["auc_sw1_queries"]["cluster_level"]; vals.append(a["mean"]); low.append(a["mean"]-a["ci95_low"]); high.append(a["ci95_high"]-a["mean"])
    fig,ax=plt.subplots(figsize=(9,4.8)); ax.bar(range(len(names)),vals,yerr=[low,high],capsize=3); ax.set_yscale("log"); ax.set_xticks(range(len(names)),[n.replace("_","\n") for n in names]); ax.set_ylabel("Normalized SW1 AUC (log scale)"); ax.set_title("Bridge14 · base-cluster means and exploratory t intervals (3 bases)"); ax.grid(axis="y",which="both",alpha=.25); fig.tight_layout(); fig.savefig(output_path,dpi=180); plt.close(fig)

def plot_bridge14_outliers(summary_path, output_path):
    """Mean/median AUC and completion counts; finite extremes remain visible."""
    d=json.loads(Path(summary_path).read_text()); per=d["main"]["per_method"]; names=list(d["main"]["methods_order"])
    means=[per[n]["metrics"]["auc_sw1_queries"]["grand_mean"] for n in names]
    meds=[per[n]["metrics"]["auc_sw1_queries"]["completed_run_descriptive"]["median"] for n in names]
    done=[per[n]["completion"]["successful"] for n in names]; attempts=[per[n]["completion"]["attempts"] for n in names]
    fig,ax=plt.subplots(figsize=(9,4.8)); x=list(range(len(names))); ax.scatter(x,means,marker="o",label="Mean (all completed runs)"); ax.scatter(x,meds,marker="D",label="Median (descriptive)")
    for i,(a,b) in enumerate(zip(done,attempts)): ax.text(i, max(means[i],meds[i])*1.15, f"{a}/{b}",ha="center",fontsize=8)
    ax.set_yscale("log"); ax.set_xticks(x,[n.replace("_","\\n") for n in names]); ax.set_ylabel("Normalized SW1 AUC (log scale)"); ax.set_title("Bridge14 · finite outliers retained; completion shown above"); ax.legend(); ax.grid(axis="y",which="both",alpha=.25); fig.tight_layout(); fig.savefig(output_path,dpi=180); plt.close(fig)
