import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 7, "font.family": "serif"})

r = pd.read_csv("results/src_detect_results.csv")

ld = r[r["split"] == "leave-day-out"].copy()
ld["order"] = ld["test"].str[4:6].astype(int)
ld = ld.sort_values("order")
ld["label"] = ld["test"].str[:3]

bl = r[r["split"] == "blocked-in-day"].copy()
bl["label"] = "B" + bl["test"].str.extract(r"(\d+)")[0]
bl = bl.sort_values("label")

xs_ld = [0, 1, 2, 3]
xs_bl = [4.8, 5.8, 6.8, 7.8, 8.8]
xticks = xs_ld + xs_bl
xlabels = list(ld["label"]) + list(bl["label"])

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))

for ax, col, title in zip(axes, ["ROC_AUC", "PR_AUC"], ["ROC-AUC", "PR-AUC"]):
    b1 = ax.bar(xs_ld, ld[col], 0.7, color="0.15", edgecolor="0.2",
                linewidth=0.5, label="Leave-day-out")
    b2 = ax.bar(xs_bl, bl[col], 0.7, color="0.8", edgecolor="0.2",
                hatch="//", linewidth=0.5, label="Blocked-in-day")
    for x, v in zip(xs_ld + xs_bl, list(ld[col]) + list(bl[col])):
        ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=5.5)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel(title)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", color="0.9", linewidth=0.5)
    ax.set_axisbelow(True)
    if col == "ROC_AUC":
        ax.axhline(0.5, color="0.3", linestyle="--", linewidth=0.7)
        ax.text(8.9, 0.52, "chance", fontsize=6, ha="right")
    else:
        ax.scatter(xs_ld + xs_bl, list(ld["prevalence"]) + list(bl["prevalence"]),
                   marker="_", s=60, color="black", linewidths=1.2,
                   label="Random guess (prevalence)", zorder=3)

axes[0].legend(fontsize=6, loc="lower left", framealpha=0.95)
axes[1].legend(fontsize=6, loc="upper right", framealpha=0.95)
fig.tight_layout()
fig.savefig("paper_figures/fig6_scores.pdf")
fig.savefig("paper_figures/fig6_scores.png", dpi=300)
print(ld[["test", "ROC_AUC", "PR_AUC"]])
print(bl[["test", "ROC_AUC", "PR_AUC"]])