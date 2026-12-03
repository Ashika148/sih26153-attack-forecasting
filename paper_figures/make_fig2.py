import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "font.family": "serif"})

df = pd.read_csv("results/label_counts.csv", header=None,
                 names=["label", "count"], encoding="latin-1")
df["label"] = df["label"].str.replace(r"[^\x00-\x7F]+", "-", regex=True).str.strip()
df = df.sort_values("count", ascending=False)

fig, ax = plt.subplots(figsize=(3.5, 3.2))
bars = ax.barh(df["label"], df["count"], color="0.4")
ax.set_xscale("log")
ax.set_xlim(1, df["count"].max() * 15)
ax.invert_yaxis()
ax.set_xlabel("Number of flows (log scale)")

for b, c in zip(bars, df["count"]):
    ax.text(c * 1.15, b.get_y() + b.get_height() / 2, f"{c:,}",
            va="center", fontsize=6.5)

fig.tight_layout()
fig.savefig("paper_figures/fig2_labels.pdf")
fig.savefig("paper_figures/fig2_labels.png", dpi=300)
print(df)