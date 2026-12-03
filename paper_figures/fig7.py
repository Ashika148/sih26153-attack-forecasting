import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 7, "font.family": "serif"})

mixes = ["0.0", "0.25", "0.5"]
frames = []
for m in mixes:
    d = pd.read_csv(f"results/forecast2_mix{m}.csv")
    d["mix"] = m
    frames.append(d)
D = pd.concat(frames)

B = D[D["task"].str.startswith("B")]
C = D[D["task"].str.startswith("C")]

b_order = ["Persistence", "LogReg features only",
           "LogReg features+stage history", "RandForest features+stage history"]
b_labels = ["Persistence", "LogReg\nfeatures", "LogReg\n+history", "RF\n+history"]
c_order = ["Kill-chain rule (reference)", "LogReg features only",
           "LogReg features+stage history", "RandForest features+stage history"]
c_labels = ["Kill-chain\nrule", "LogReg\nfeatures", "LogReg\n+history", "RF\n+history"]

Bp = B.pivot(index="model", columns="mix", values="acc_on_changes").reindex(b_order)[mixes]
Cp = C.pivot(index="model", columns="mix", values="acc").reindex(c_order)[mixes]
print(Bp)
print(Cp)

styles = [("0.9", ""), ("0.6", "//"), ("0.2", "")]
w = 0.26
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))

for ax, P, labels, ylab, title in [
    (axes[0], Bp, b_labels, "Accuracy on stage changes", "(a) Task B: stage at t+K"),
    (axes[1], Cp, c_labels, "Accuracy", "(b) Task C: next stage after a change"),
]:
    x = np.arange(len(P))
    for i, (m, (col, hatch)) in enumerate(zip(mixes, styles)):
        vals = P[m].to_numpy()
        ax.bar(x + (i - 1) * w, vals, w, color=col, hatch=hatch,
               edgecolor="0.2", linewidth=0.5, label=f"mix {m}")
        for xx, v in zip(x + (i - 1) * w, vals):
            ax.text(xx, v + 0.015, f"{v:.2f}", ha="center", fontsize=5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylab)
    ax.set_ylim(0, 1.1)
    ax.set_title(title, fontsize=7)
    ax.grid(axis="y", color="0.9", linewidth=0.5)
    ax.set_axisbelow(True)

axes[1].legend(fontsize=6, loc="lower right", framealpha=0.95)
fig.tight_layout()
fig.savefig("paper_figures/fig7_forecast.pdf")
fig.savefig("paper_figures/fig7_forecast.png", dpi=300)
print("saved")