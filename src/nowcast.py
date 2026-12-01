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
y = (W["stage"] != "Benign").to_numpy()
day = W["day"].to_numpy()

rows = []
for d in sorted(set(day)):
    te = day == d
    tr = ~te
    if y[te].sum() == 0:
        continue
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=3000, class_weight="balanced")
    clf.fit(sc.transform(X[tr]), y[tr])
    p = clf.predict_proba(sc.transform(X[te]))[:, 1]
    rows.append({
        "test_day": d,
        "attack_windows": int(y[te].sum()),
        "prevalence": round(float(y[te].mean()), 3),
        "PR_AUC": round(average_precision_score(y[te], p), 3),
        "ROC_AUC": round(roc_auc_score(y[te], p), 3),
    })

res = pd.DataFrame(rows)
print("Detect attack in the CURRENT window, leave-one-day-out:")
print(res.to_string(index=False))
res.to_csv(r"D:\sih26153-attack-forecasting\results\nowcast_results.csv", index=False)