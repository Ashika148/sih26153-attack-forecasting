import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score

MIX = str(float(sys.argv[1])) if len(sys.argv) > 1 else "0.25"
PATH = rf"D:\sih26153-attack-forecasting\data\processed\sim_campaigns_mix{MIX}.parquet"
OUT = rf"D:\sih26153-attack-forecasting\results\forecast_mix{MIX}.csv"
L = 5   # history windows used as features
K = 5   # forecast horizon in minutes

FEATS = ["n_flows", "n_dst", "n_dport", "frac_one_pkt", "frac_short", "frac_syn",
         "frac_rst", "frac_psh", "mean_fwd", "mean_bwd", "mean_size", "logdur"]
STAGES = ["Benign", "Reconnaissance", "Initial Access", "Command and Control", "Impact"]

D = pd.read_parquet(PATH).sort_values(["campaign", "t"]).reset_index(drop=True)
D[FEATS] = np.sign(D[FEATS]) * np.log1p(np.abs(D[FEATS]))
D["sid"] = D["stage"].map({s: i for i, s in enumerate(STAGES)})
g = D.groupby("campaign")

# lagged feature history (current window + L-1 previous)
parts = []
for l in range(L):
    sh = g[FEATS].shift(l)
    sh.columns = [f"{c}_l{l}" for c in FEATS]
    parts.append(sh)
XF = pd.concat(parts, axis=1).fillna(0).to_numpy()

# stage-history features (assumes a detector already tells us each past window's stage)
oh = [np.eye(5)[g["sid"].shift(l).fillna(0).astype(int).to_numpy()] for l in range(L)]
chg = (D["sid"] != g["sid"].shift(1)).astype(int)
run_id = chg.groupby(D["campaign"]).cumsum()
run_len = D.groupby(["campaign", run_id]).cumcount() + 1
XL = np.hstack([XF] + oh + [np.log1p(run_len.clip(upper=60)).to_numpy()[:, None]])

# targets
fut_any = sum(g["sid"].shift(-j).fillna(0).gt(0).astype(int) for j in range(1, K + 1)) > 0
fut_stage = g["sid"].shift(-K).fillna(0).astype(int).to_numpy()
cur = D["sid"].to_numpy()
grp = D["campaign"].to_numpy()
gkf = GroupKFold(n_splits=5)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))


# ---------- Task A: onset warning (host is Benign now; attack in next K minutes?) ----------
mA = cur == 0
XA, yA, gA = XF[mA], fut_any.to_numpy()[mA], grp[mA]
print(f"MIX={MIX}  K={K}  L={L}")
print(f"\nTask A: onset warning. Benign rows: {mA.sum()}, base rate: {yA.mean():.4f}")
rowsA = []
for name, mk in [("LogReg", lambda: make_pipeline(StandardScaler(),
                  LogisticRegression(max_iter=300, class_weight="balanced"))),
                 ("RandForest", lambda: RandomForestClassifier(
                  n_estimators=150, min_samples_leaf=5, class_weight="balanced_subsample",
                  random_state=0, n_jobs=-1))]:
    p = np.zeros(len(yA))
    for tr, te in gkf.split(XA, yA, gA):
        m = mk().fit(XA[tr], yA[tr])
        p[te] = m.predict_proba(XA[te])[:, 1]
    rowsA.append({"task": "A_onset", "model": name, "base_rate": round(yA.mean(), 4),
                  "PR_AUC": round(average_precision_score(yA, p), 3),
                  "ROC_AUC": round(roc_auc_score(yA, p), 3)})
A = pd.DataFrame(rowsA)
print(A.to_string(index=False))

# ---------- Task B: next-stage forecast (host is in an attack stage now; stage at t+K?) ----------
mB = cur > 0
yB, cB, gB = fut_stage[mB], cur[mB], grp[mB]
changed = yB != cB
print(f"\nTask B: stage at t+{K}. Attack rows: {mB.sum()}, rows where stage changes: {changed.sum()}")


def oof(X):
    pred = np.zeros(len(yB), dtype=int)
    for tr, te in gkf.split(X, yB, gB):
        pred[te] = lr().fit(X[tr], yB[tr]).predict(X[te])
    return pred


rowsB = []
for name, pred in [("Persistence", cB),
                   ("LogReg features only", oof(XF[mB])),
                   ("LogReg features+stage history", oof(XL[mB]))]:
    rowsB.append({"task": "B_next_stage", "model": name,
                  "acc_all": round((pred == yB).mean(), 3),
                  "acc_on_changes": round((pred[changed] == yB[changed]).mean(), 3)})
B = pd.DataFrame(rowsB)
print(B.to_string(index=False))

pd.concat([A, B]).to_csv(OUT, index=False)
print("\nSaved:", OUT)