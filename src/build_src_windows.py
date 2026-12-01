import glob, os
import numpy as np
import pandas as pd

IN = r"D:\sih26153-attack-forecasting\data\processed"
OUT = r"D:\sih26153-attack-forecasting\data\processed\src_windows.parquet"

USE = ["Timestamp", "Source IP", "Destination IP", "Destination Port", "stage",
       "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
       "Average Packet Size", "SYN Flag Count", "RST Flag Count", "PSH Flag Count"]

parts = []
for f in sorted(glob.glob(os.path.join(IN, "*.parquet"))):
    b = os.path.basename(f)
    if b.startswith("windows") or b.startswith("src_windows"):
        continue
    df = pd.read_parquet(f, columns=USE)
    df["win"] = df["Timestamp"].dt.floor("1min")
    df["is_att"] = df["stage"] != "Benign"
    df["one_pkt"] = (df["Total Fwd Packets"] <= 1).astype(float)
    df["short"] = (df["Flow Duration"] < 1000).astype(float)
    df["syn"] = (df["SYN Flag Count"] > 0).astype(float)
    df["rst"] = (df["RST Flag Count"] > 0).astype(float)
    df["psh"] = (df["PSH Flag Count"] > 0).astype(float)
    df["logdur"] = np.log1p(df["Flow Duration"].clip(lower=0))

    g = df.groupby(["win", "Source IP"])
    s = g.agg(
        n_flows=("stage", "size"),
        n_dst=("Destination IP", "nunique"),
        n_dport=("Destination Port", "nunique"),
        frac_one_pkt=("one_pkt", "mean"),
        frac_short=("short", "mean"),
        frac_syn=("syn", "mean"),
        frac_rst=("rst", "mean"),
        frac_psh=("psh", "mean"),
        mean_fwd=("Total Fwd Packets", "mean"),
        mean_bwd=("Total Backward Packets", "mean"),
        mean_size=("Average Packet Size", "mean"),
        logdur=("logdur", "mean"),
        n_attack=("is_att", "sum"),
    ).reset_index()

    # stage of this source in this window = most common attack stage, else Benign
    att = df[df["is_att"]].groupby(["win", "Source IP", "stage"]).size()
    if len(att):
        top = att.reset_index(name="c").sort_values("c").drop_duplicates(
            ["win", "Source IP"], keep="last")[["win", "Source IP", "stage"]]
        s = s.merge(top, on=["win", "Source IP"], how="left")
    else:
        s["stage"] = np.nan
    s["stage"] = s["stage"].fillna("Benign")
    s["is_attack"] = (s["n_attack"] >= 1) & (s["stage"] != "Benign")
    s["file"] = b.split(".")[0]
    parts.append(s)
    print(b.split(".")[0], "->", len(s), "source-windows")

S = pd.concat(parts, ignore_index=True).sort_values("win").reset_index(drop=True)
S["day"] = S["win"].dt.strftime("%a %d-%b")
S.to_parquet(OUT, index=False)

print()
print("Total source-windows:", len(S))
print("Attack source-windows per stage:")
print(S[S["is_attack"]]["stage"].value_counts())
print()
print("Attack rows per day:")
print(S[S["is_attack"]].groupby("day").size())
print("Distinct attacker IPs per stage:")
print(S[S["is_attack"]].groupby("stage")["Source IP"].nunique())