import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 7, "font.family": "serif"})

w = pd.read_parquet("data/processed/windows1min.parquet").reset_index()
print(list(w.columns))

tcol = next((c for c in w.columns
             if pd.api.types.is_datetime64_any_dtype(w[c])), None)
if tcol is None:
    for c in w.columns:
        if "time" in str(c).lower() or "window" in str(c).lower():
            try:
                w[c] = pd.to_datetime(w[c])
                tcol = c
                break
            except Exception:
                pass
if tcol is None:
    raise SystemExit("No time column found. Send me the column list printed above.")

w[tcol] = pd.to_datetime(w[tcol])
w["date"] = w[tcol].dt.date
days = sorted(w["date"].unique())

order = ["Benign", "Reconnaissance", "Initial Access",
         "Command and Control", "Impact"]
names = ["Benign", "Recon-\nnaissance", "Initial\nAccess",
         "Command and\nControl", "Impact"]
marks = {"Benign": ".", "Reconnaissance": "s", "Initial Access": "^",
         "Command and Control": "D", "Impact": "o"}
ypos = {s: i for i, s in enumerate(order)}

fig, axes = plt.subplots(1, len(days), figsize=(7.0, 2.6), sharey=True)
if len(days) == 1:
    axes = [axes]

for ax, d in zip(axes, days):
    sub = w[w["date"] == d]
    for s in order:
        m = sub[sub["stage"] == s]
        hours = m[tcol].dt.hour + m[tcol].dt.minute / 60
        ax.scatter(hours, [ypos[s]] * len(m),
                   s=2 if s == "Benign" else 9,
                   marker=marks[s],
                   color="0.75" if s == "Benign" else "0.1",
                   linewidths=0)
    ax.set_xlim(8, 17.5)
    ax.set_xticks([9, 12, 15])
    ax.set_title(pd.Timestamp(d).strftime("%a %d %b"), fontsize=7)
    ax.grid(axis="y", color="0.9", linewidth=0.5)

axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels(names)
axes[0].set_ylim(len(order) - 0.5, -0.5)
fig.supxlabel("Hour of day (July 2017)", fontsize=7)

fig.tight_layout()
fig.savefig("paper_figures/fig4_timeline.pdf")
fig.savefig("paper_figures/fig4_timeline.png", dpi=300)
print("saved")