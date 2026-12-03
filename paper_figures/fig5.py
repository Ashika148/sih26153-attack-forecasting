import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 7, "font.family": "serif"})

wn = pd.read_csv("results/nowcast2_results.csv").sort_values("block")
ps = pd.read_csv("results/src_detect_results.csv")
ps = ps[ps["split"] == "blocked-in-day"].copy()
ps["block"] = ps["test"].str.extract(r"(\d+)").astype(int)
ps = ps.sort_values("block")

x = np.arange(5)
w = 0.26
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))

panels = [("ROC-AUC", "LR_ROC_AUC", "RF_ROC_AUC", "ROC_AUC"),
          ("PR-AUC", "LR_PR_AUC", "RF_PR_AUC", "PR_AUC")]

for ax, (title, lr, rf, srcc) in zip(axes, panels):
    ax.bar(x - w, wn[lr], w, color="0.85", edgecolor="0.2", hatch="//",
           linewidth=0.5, label="Whole network (LR)")
    ax.bar(x, wn[rf], w, color="0.6", edgecolor="0.2", hatch="..",
           linewidth=0.5, label="Whole network (RF)")
    ax.bar(x + w, ps[srcc], w, color="0.15", edgecolor="0.2",
           linewidth=0.5, label="Per source")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Block {i}" for i in range(5)])
    ax.set_ylabel(title)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", color="0.9", linewidth=0.5)
    ax.set_axisbelow(True)
    if title == "ROC-AUC":
        ax.axhline(0.5, color="0.3", linestyle="--", linewidth=0.7)
        ax.text(4.45, 0.52, "chance", fontsize=6, ha="right")

axes[0].legend(fontsize=6, loc="lower left", framealpha=0.95)
fig.tight_layout()
fig.savefig("paper_figures/fig5_compare.pdf")
fig.savefig("paper_figures/fig5_compare.png", dpi=300)
print("saved")