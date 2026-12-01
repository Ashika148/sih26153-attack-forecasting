import glob, os
import numpy as np
import pandas as pd

IN = r"D:\sih26153-attack-forecasting\data\processed"
OUT = r"D:\sih26153-attack-forecasting\data\processed\windows1min_v2.parquet"
WIN = "1min"
MIN_ATTACK_FLOWS = 3

USE = ["Timestamp", "Source IP", "Destination IP", "Destination Port", "stage",
       "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
       "Average Packet Size", "SYN Flag Count", "RST Flag Count", "PSH Flag Count"]


def entropy(s):
    p = s.value_counts(normalize=True).to_numpy()
    return float(-(p * np.log2(p)).sum())


out = []
for f in sorted(glob.glob(os.path.join(IN, "*.parquet"))):
    if os.path.basename(f).startswith("windows"):
        continue
    name = os.path.basename(f).split(".")[0]
    df = pd.read_parquet(f, columns=USE)
    df["win"] = df["Timestamp"].dt.floor(WIN)
    for win, g in df.groupby("win"):
        n = len(g)
        src = g["Source IP"].value_counts()
        pair = g.groupby(["Source IP", "Destination IP"]).size()
        dport = g["Destination Port"].value_counts()
        att = g[g["stage"] != "Benign"]
        stage = "Benign"
        if len(att) >= MIN_ATTACK_FLOWS:
            stage = att["stage"].value_counts().idxmax()
        out.append({
            "window_start": win,
            "n_flows": n,
            "n_src": len(src),
            "n_dst": g["Destination IP"].nunique(),
            "n_dport": len(dport),
            "top_src_share": src.iloc[0] / n,
            "top_pair_share": pair.max() / n,
            "top_dport_share": dport.iloc[0] / n,
            "src_entropy": entropy(g["Source IP"]),
            "dport_entropy": entropy(g["Destination Port"]),
            "frac_one_pkt": float((g["Total Fwd Packets"] <= 1).mean()),
            "frac_short": float((g["Flow Duration"] < 1000).mean()),
            "frac_syn": float((g["SYN Flag Count"] > 0).mean()),
            "frac_rst": float((g["RST Flag Count"] > 0).mean()),
            "frac_psh": float((g["PSH Flag Count"] > 0).mean()),
            "mean_fwd_pkts": g["Total Fwd Packets"].mean(),
            "mean_bwd_pkts": g["Total Backward Packets"].mean(),
            "mean_pkt_size": g["Average Packet Size"].mean(),
            "log_duration_mean": float(np.log1p(g["Flow Duration"].clip(lower=0)).mean()),
            "n_attack": len(att),
            "stage": stage,
            "file": name,
        })
    print(name, "done")

W = pd.DataFrame(out).sort_values("window_start").reset_index(drop=True)
W["day"] = W["window_start"].dt.strftime("%a %d-%b")
W.to_parquet(OUT, index=False)

print()
print("Total windows:", len(W))
print("Share of flows that are attack flows, per stage (median):")
W["attack_share"] = W["n_attack"] / W["n_flows"]
print(W.groupby("stage")["attack_share"].median().round(3))