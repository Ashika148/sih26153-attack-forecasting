import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

PATH = r"D:\sih26153-attack-forecasting\data\processed\src_windows.parquet"
S = pd.read_parquet(PATH).sort_values("win").reset_index(drop=True)

META = ["win", "Source IP", "stage", "is_attack", "n_attack", "file", "day"]
FEATS = [c for c in S.columns if c not in META]
X = S[FEATS].astype("float64").fillna(0).to_numpy()
X = np.sign(X) * np.log1p(np.abs(X))
y = S["is_attack"].to_numpy().astype(bool)
day = S["day"].to_numpy()
print("Features used:", FEATS)
print()


def fit_eval(tr, te):
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                min_samples_leaf=3, random_state=0, n_jobs=-1)
    rf.fit(X[tr], y[tr])
    p = rf.predict_proba(X[te])[:, 1]
    return p


rows = []
# 1) leave-one-day-out (unseen attack type)
for d in sorted(set(day)):
    te = day == d
    if y[te].sum() == 0 or y[~te].sum() == 0:
        continue
    p = fit_eval(~te, te)
    rows.append({"split": "leave-day-out", "test": d, "attacks": int(y[te].sum()),
                 "prevalence": round(float(y[te].mean()), 4),
                 "PR_AUC": round(average_precision_score(y[te], p), 3),
                 "ROC_AUC": round(roc_auc_score(y[te], p), 3)})

# 2) blocked time split within each day (seen attack type), 5 blocks, gap of 5 minutes
pos = S.groupby("day").cumcount().to_numpy()
n = S.groupby("day")["day"].transform("size").to_numpy()
block = np.minimum((pos / n * 5).astype(int), 4)
for b in range(5):
    te = block == b
    purge = np.zeros(len(S), dtype=bool)
    for d in np.unique(day):
        idx = np.where(day == d)[0]
        t = np.where(te[idx])[0]
        if len(t) == 0:
            continue
        w = S["win"].iloc[idx]
        lo = w.iloc[t.min()] - pd.Timedelta(minutes=5)
        hi = w.iloc[t.max()] + pd.Timedelta(minutes=5)
        purge[idx[((w >= lo) & (w <= hi)).to_numpy()]] = True
    tr = ~purge
    if y[te].sum() == 0 or y[tr].sum() == 0:
        continue
    p = fit_eval(tr, te)
    rows.append({"split": "blocked-in-day", "test": f"block {b}", "attacks": int(y[te].sum()),
                 "prevalence": round(float(y[te].mean()), 4),
                 "PR_AUC": round(average_precision_score(y[te], p), 3),
                 "ROC_AUC": round(roc_auc_score(y[te], p), 3)})

res = pd.DataFrame(rows)
print(res.to_string(index=False))
res.to_csv(r"D:\sih26153-attack-forecasting\results\src_detect_results.csv", index=False)