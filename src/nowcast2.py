import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

PATH = r"D:\sih26153-attack-forecasting\data\processed\windows1min_v2.parquet"
W = pd.read_parquet(PATH).sort_values("window_start").reset_index(drop=True)

META = ["window_start", "stage", "file", "day", "n_attack"]
FEATS = [c for c in W.columns if c not in META]
X = W[FEATS].astype("float64").fillna(0).to_numpy()
X = np.sign(X) * np.log1p(np.abs(X))
y = (W["stage"] != "Benign").to_numpy()
day = W["day"].to_numpy()

pos = W.groupby("day").cumcount().to_numpy()
n = W.groupby("day")["day"].transform("size").to_numpy()
block = np.minimum((pos / n * 5).astype(int), 4)
GAP = 5

rows = []
for b in range(5):
    te = block == b
    purge = np.zeros(len(W), dtype=bool)
    for d in np.unique(day):
        idx = np.where(day == d)[0]
        t = np.where(te[idx])[0]
        if len(t) == 0:
            continue
        r = np.arange(len(idx))
        near = (r >= t.min() - GAP) & (r <= t.max() + GAP)
        purge[idx[near]] = True
    tr = ~purge
    if y[te].sum() == 0 or y[tr].sum() == 0:
        continue

    sc = StandardScaler().fit(X[tr])
    lr = LogisticRegression(max_iter=3000, class_weight="balanced")
    lr.fit(sc.transform(X[tr]), y[tr])
    p_lr = lr.predict_proba(sc.transform(X[te]))[:, 1]

    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                min_samples_leaf=3, random_state=0, n_jobs=-1)
    rf.fit(X[tr], y[tr])
    p_rf = rf.predict_proba(X[te])[:, 1]

    rows.append({
        "block": b,
        "attack_windows": int(y[te].sum()),
        "prevalence": round(float(y[te].mean()), 3),
        "LR_PR_AUC": round(average_precision_score(y[te], p_lr), 3),
        "LR_ROC_AUC": round(roc_auc_score(y[te], p_lr), 3),
        "RF_PR_AUC": round(average_precision_score(y[te], p_rf), 3),
        "RF_ROC_AUC": round(roc_auc_score(y[te], p_rf), 3),
    })

res = pd.DataFrame(rows)
print("Detect attack in the CURRENT window, blocked time split within days:")
print(res.to_string(index=False))
print()
print("Average:")
print(res.drop(columns="block").mean().round(3))
res.to_csv(r"D:\sih26153-attack-forecasting\results\nowcast2_results.csv", index=False)