import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

MIX = str(float(sys.argv[1])) if len(sys.argv) > 1 else "0.25"
PATH = rf"D:\sih26153-attack-forecasting\data\processed\sim_campaigns_mix{MIX}.parquet"
OUT = rf"D:\sih26153-attack-forecasting\results\forecast2_mix{MIX}.csv"
L = 5
K = 5

FEATS = ["n_flows", "n_dst", "n_dport", "frac_one_pkt", "frac_short", "frac_syn",
         "frac_rst", "frac_psh", "mean_fwd", "mean_bwd", "mean_size", "logdur"]
STAGES = ["Benign", "Reconnaissance", "Initial Access", "Command and Control", "Impact"]

D = pd.read_parquet(PATH).sort_values(["campaign", "t"]).reset_index(drop=True)
D[FEATS] = np.sign(D[FEATS]) * np.log1p(np.abs(D[FEATS]))
D["sid"] = D["stage"].map({s: i for i, s in enumerate(STAGES)})
g = D.groupby("campaign")

# lagged feature history
parts = []
for l in range(L):
    sh = g[FEATS].shift(l)
    sh.columns = [f"{c}_l{l}" for c in FEATS]
    parts.append(sh)
XF = pd.concat(parts, axis=1).fillna(0).to_numpy()

# stage-history features + run length (time spent in the current stage)
oh = [np.eye(5)[g["sid"].shift(l).fillna(0).astype(int).to_numpy()] for l in range(L)]
chg = (D["sid"] != g["sid"].shift(1)).astype(int)
run_id = chg.groupby(D["campaign"]).cumsum()
run_len = D.groupby(["campaign", run_id]).cumcount() + 1
XL = np.hstack([XF] + oh + [np.log1p(run_len.clip(upper=60)).to_numpy()[:, None]])

# targets
cur = D["sid"].to_numpy()
grp = D["campaign"].to_numpy()
fut_stage = g["sid"].shift(-K).fillna(0).astype(int).to_numpy()

# next DIFFERENT stage, and how many minutes until it starts
nxt = g["sid"].shift(-1)
is_end = nxt.notna() & (nxt != D["sid"])
D["nxt_stage"] = nxt.where(is_end)
D["end_t"] = D["t"].where(is_end)
g2 = D.groupby("campaign")
nxt_stage = g2["nxt_stage"].bfill().to_numpy()
delta = (g2["end_t"].bfill() + 1 - D["t"]).to_numpy()
within = delta <= K          # a stage change happens within K minutes (NaN -> False)

gkf = GroupKFold(n_splits=5)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))


def rf():
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                  random_state=0, n_jobs=-1)


def oof(X, y, groups, mk):
    pred = np.zeros(len(y), dtype=int)
    for tr, te in gkf.split(X, y, groups):
        pred[te] = mk().fit(X[tr], y[tr]).predict(X[te])
    return pred


print(f"MIX={MIX}  K={K}  L={L}")

# ---------- Task B: stage at t+K, host in an attack stage now ----------
mB = cur > 0
yB, cB, gB = fut_stage[mB], cur[mB], grp[mB]
changed = yB != cB
print(f"\nTask B: stage at t+{K}. Attack rows: {mB.sum()}, rows where stage changes: {changed.sum()}")
rowsB = []
for name, pred in [("Persistence", cB),
                   ("LogReg features only", oof(XF[mB], yB, gB, lr)),
                   ("LogReg features+stage history", oof(XL[mB], yB, gB, lr)),
                   ("RandForest features+stage history", oof(XL[mB], yB, gB, rf))]:
    rowsB.append({"task": "B_stage_at_tK", "model": name,
                  "acc_all": round((pred == yB).mean(), 3),
                  "acc_on_changes": round((pred[changed] == yB[changed]).mean(), 3)})
B = pd.DataFrame(rowsB)
print(B.to_string(index=False))

# ---------- Task C: which stage comes next, given a change happens within K minutes ----------
mC = (cur > 0) & within
yC = nxt_stage[mC].astype(int)
cC, gC = cur[mC], grp[mC]
print(f"\nTask C: next stage given a change within {K} min. Rows: {mC.sum()}, "
      f"campaigns: {len(np.unique(gC))}")
print("Class counts (0=Benign,1=Recon,2=InitAccess,3=C2,4=Impact):",
      np.bincount(yC, minlength=5).tolist())
succ = {1: 2, 2: 3, 3: 4, 4: 0}
rule = np.array([succ[c] for c in cC])
rowsC = []
for name, pred in [("Kill-chain rule (reference)", rule),
                   ("LogReg features only", oof(XF[mC], yC, gC, lr)),
                   ("LogReg features+stage history", oof(XL[mC], yC, gC, lr)),
                   ("RandForest features+stage history", oof(XL[mC], yC, gC, rf))]:
    rowsC.append({"task": "C_next_given_change", "model": name,
                  "acc": round((pred == yC).mean(), 3)})
C = pd.DataFrame(rowsC)
print(C.to_string(index=False))

pd.concat([B, C]).to_csv(OUT, index=False)
print("\nSaved:", OUT)