import glob, os
import numpy as np
import pandas as pd

IN = r"D:\sih26153-attack-forecasting\data\processed"
OUT = r"D:\sih26153-attack-forecasting\data\processed\windows.parquet"
WIN = "1min"
MIN_ATTACK_FLOWS = 3

SUM_COLS = ["SYN Flag Count", "ACK Flag Count", "FIN Flag Count",
            "RST Flag Count", "PSH Flag Count", "URG Flag Count"]
MEAN_COLS = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
             "Total Length of Fwd Packets", "Total Length of Bwd Packets",
             "Flow IAT Mean", "Flow IAT Std", "Average Packet Size",
             "Down/Up Ratio", "Init_Win_bytes_forward"]
USE = ["Timestamp", "Source IP", "Destination IP", "Destination Port",
       "stage"] + SUM_COLS + MEAN_COLS

all_windows = []
for f in sorted(glob.glob(os.path.join(IN, "*.parquet"))):
    if os.path.basename(f).startswith("windows"):
        continue
    name = os.path.basename(f).split(".")[0]
    df = pd.read_parquet(f, columns=USE)
    df["win"] = df["Timestamp"].dt.floor(WIN)
    g = df.groupby("win")

    w = pd.DataFrame({
        "n_flows": g.size(),
        "n_src": g["Source IP"].nunique(),
        "n_dst": g["Destination IP"].nunique(),
        "n_dport": g["Destination Port"].nunique(),
    })
    # busiest single source in the window (scan / flood indicator)
    per_src = df.groupby(["win", "Source IP"]).size()
    w["max_src_flows"] = per_src.groupby("win").max()

    for c in SUM_COLS:
        w[c.replace(" Flag Count", "").lower() + "_sum"] = g[c].sum()
    for c in MEAN_COLS:
        w[c.lower().replace("/", "_").replace(" ", "_") + "_mean"] = g[c].mean()

    # label of the window = dominant attack stage (if enough attack flows)
    att = df[df["stage"] != "Benign"].groupby(["win", "stage"]).size().unstack(fill_value=0)
    if att.empty:
        w["n_attack"] = 0
        w["stage"] = "Benign"
    else:
        w["n_attack"] = att.sum(axis=1).reindex(w.index).fillna(0).astype(int)
        w["stage"] = att.idxmax(axis=1).reindex(w.index)
        w.loc[w["n_attack"] < MIN_ATTACK_FLOWS, "stage"] = "Benign"
        w["stage"] = w["stage"].fillna("Benign")

    w["file"] = name
    all_windows.append(w)
    print(name, "->", len(w), "windows")

W = pd.concat(all_windows).sort_index()
W.index.name = "window_start"
W = W.reset_index()
W["day"] = W["window_start"].dt.strftime("%a %d-%b")
W.to_parquet(OUT, index=False)

print()
print("Total windows:", len(W))
print("Number of feature columns:", W.shape[1] - 5)
print()
print("Windows per ATT&CK stage:")
print(W["stage"].value_counts())
print()
print("Windows per day and stage:")
print(pd.crosstab(W["day"], W["stage"]))