import sys
import numpy as np
import pandas as pd

IN = r"D:\sih26153-attack-forecasting\data\processed\src_windows.parquet"
SEED = 42
N_CAMPAIGNS = 300
T = 240                 # minutes per host
PRECURSOR_MIN = 3       # minutes before a stage change that can show the next stage
PRECURSOR_MIX = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25   # 0 = no precursor
OUT = rf"D:\sih26153-attack-forecasting\data\processed\sim_campaigns_mix{PRECURSOR_MIX}.parquet"
rng = np.random.default_rng(SEED)

FEATS = ["n_flows", "n_dst", "n_dport", "frac_one_pkt", "frac_short", "frac_syn",
         "frac_rst", "frac_psh", "mean_fwd", "mean_bwd", "mean_size", "logdur"]
COUNT = {"n_flows", "n_dst", "n_dport", "mean_fwd", "mean_bwd", "mean_size"}
FRAC = {c for c in FEATS if c.startswith("frac_")}
STAGES = ["Reconnaissance", "Initial Access", "Command and Control", "Impact"]
DWELL = {"Reconnaissance": 8, "Initial Access": 10, "Command and Control": 25, "Impact": 10}

S = pd.read_parquet(IN)
pool = {"Benign": S[~S["is_attack"]][FEATS].sample(50000, random_state=SEED).to_numpy()}
for st in STAGES:
    pool[st] = S[S["is_attack"] & (S["stage"] == st)][FEATS].to_numpy()


def draw(st):
    v = pool[st][rng.integers(len(pool[st]))].astype("float64").copy()
    for j, c in enumerate(FEATS):
        if c in COUNT:
            v[j] *= np.exp(rng.normal(0, 0.2))
        elif c in FRAC:
            v[j] = np.clip(v[j] + rng.normal(0, 0.03), 0, 1)
        else:
            v[j] += rng.normal(0, 0.2)
    return v


def make_labels():
    seq = list(STAGES)
    if rng.random() < 0.3:          # 30% skip reconnaissance
        seq = seq[1:]
    path = []
    for s in seq:
        path.append(s)
        if rng.random() < 0.15:     # 15% stop after each stage
            break
    labels = ["Benign"] * int(rng.integers(20, 120))
    for s in path:
        labels += [s] * int(rng.geometric(1 / DWELL[s]))
    labels += ["Benign"] * max(0, T - len(labels))
    return labels[:T]


rows = []
for c in range(N_CAMPAIGNS):
    lab = make_labels()
    shown = list(lab)
    for t in range(1, T):
        if lab[t] != "Benign" and lab[t] != lab[t - 1]:      # a stage starts at t
            for k in range(max(0, t - PRECURSOR_MIN), t):
                if rng.random() < PRECURSOR_MIX:
                    shown[k] = lab[t]                        # traffic looks like next stage
    for t in range(T):
        v = draw(shown[t])
        r = {"campaign": c, "t": t, "stage": lab[t]}
        r.update(dict(zip(FEATS, v)))
        rows.append(r)

D = pd.DataFrame(rows)
D.to_parquet(OUT, index=False)

print("PRECURSOR_MIX:", PRECURSOR_MIX)
print("Saved to:", OUT)
print("Rows:", len(D), " Campaigns:", N_CAMPAIGNS)
print()
print("Rows per stage:")
print(D["stage"].value_counts())
print()
prev = D.groupby("campaign")["stage"].shift(1)
m = D["stage"] != prev
tr = pd.crosstab(prev[m & prev.notna()], D["stage"][m & prev.notna()])
print("Observed stage changes (rows = from, columns = to):")
print(tr)