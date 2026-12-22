from pathlib import Path
from bridge_grpo.visualization import plot_bridge13, plot_bridge14, plot_bridge14_outliers
r=Path(__file__).resolve().parents[1]
plot_bridge13(r/"studies/terminal-tilt-single-base/results/summary.json",r/"figures/bridge13_auc.png")
plot_bridge14(r/"studies/terminal-tilt-multi-base/results/summary.json",r/"figures/bridge14_auc.png")
plot_bridge14_outliers(r/"studies/terminal-tilt-multi-base/results/summary.json",r/"figures/bridge14_outliers.png")
print("Regenerated aggregate figures from archived summary JSON.")
