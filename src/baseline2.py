import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

PATH = r"D:\sih26153-attack-forecasting\data\processed\windows1min.parquet"
W = pd.read_parquet(PATH).sort_values("window_start").reset_index(drop=True)

META = ["window_start", "stage", "file", "day", "n_attack"]
FEATS = [c for c in W.columns if c not in META]
X = W[FEATS].astype("float64").fillna(0).to_numpy()
X = np.sign(X) * np.log1p(np.abs(X))
attack = (W["stage"] != "Benign").to_numpy()
day_idx = W.groupby("day", sort=False).indices


def make(L, K):
    Xs, ys, ds = [], [], []
    for d, idx in day_idx.items():
        idx = np.sort(idx)
        n = len(idx)
        for i in range(L - 1, n - K):
            if attack[idx[i]]:
                continue                      # only currently quiet windows
            Xs.append(X[idx[i - L + 1: i + 1]].ravel())
            ys.append(bool(attack[idx[i + 1: i + K + 1]].any()))
            ds.append(d)
    return np.array(Xs), np.array(ys), np.array(ds)


test_days = [d for d in day_idx if d.startswith(("Tue", "Wed", "Thu", "Fri"))]
rows = []
for K in (1, 2, 5):
    for L in (1, 3):
        Xa, ya, da = make(L, K)
        for d in test_days:
            te = da == d
            tr = ~te
            if ya[te].sum() == 0 or ya[tr].sum() == 0:
                continue
            sc = StandardScaler().fit(Xa[tr])
            clf = LogisticRegression(max_iter=3000, class_weight="balanced")
            clf.fit(sc.transform(Xa[tr]), ya[tr])
            p = clf.predict_proba(sc.transform(Xa[te]))[:, 1]
            rows.append({
                "K": K, "L": L, "test_day": d,
                "positives": int(ya[te].sum()),
                "prevalence": round(float(ya[te].mean()), 3),
                "PR_AUC": round(average_precision_score(ya[te], p), 3),
                "ROC_AUC": round(roc_auc_score(ya[te], p), 3),
            })

res = pd.DataFrame(rows)
print("Per held-out day:")
print(res.to_string(index=False))
print()
print("Average over held-out days (PR_AUC should beat prevalence):")
print(res.groupby(["K", "L"])[["prevalence", "PR_AUC", "ROC_AUC"]].mean().round(3))
res.to_csv(r"D:\sih26153-attack-forecasting\results\baseline2_results.csv", index=False)