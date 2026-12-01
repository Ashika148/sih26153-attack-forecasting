import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

PATH = r"D:\sih26153-attack-forecasting\data\processed\windows.parquet"
W = pd.read_parquet(PATH).sort_values("window_start").reset_index(drop=True)

META = ["window_start", "stage", "file", "day", "n_attack"]
FEATS = [c for c in W.columns if c not in META]
X = W[FEATS].astype("float64").fillna(0).to_numpy()
X = np.sign(X) * np.log1p(np.abs(X))      # signed log: tames huge values
stage = W["stage"].to_numpy()
day_idx = W.groupby("day", sort=False).indices


def make_samples(L, K):
    Xs, ys, cur, pos = [], [], [], []
    for d, idx in day_idx.items():
        idx = np.sort(idx)
        n = len(idx)
        for i in range(L - 1, n - K):
            Xs.append(X[idx[i - L + 1: i + 1]].ravel())
            ys.append(stage[idx[i + K]])
            cur.append(stage[idx[i]])
            pos.append(i / n)
    return np.array(Xs), np.array(ys), np.array(cur), np.array(pos)


rows = []
for K in (1, 2, 4):
    for L in (1, 5):
        Xa, ya, ca, pa = make_samples(L, K)
        tr, te = pa < 0.7, pa >= 0.7
        sc = StandardScaler().fit(Xa[tr])
        clf = LogisticRegression(max_iter=3000, class_weight="balanced")
        clf.fit(sc.transform(Xa[tr]), ya[tr])
        pred = clf.predict(sc.transform(Xa[te]))
        yt, ct = ya[te], ca[te]

        on = (ct == "Benign") & (yt != "Benign")      # attack about to start
        quiet = (ct == "Benign") & (yt == "Benign")   # stays quiet
        rows.append({
            "K": K, "history_L": L,
            "macro_F1": round(f1_score(yt, pred, average="macro", zero_division=0), 3),
            "onsets_in_test": int(on.sum()),
            "onset_recall": round(float((pred[on] != "Benign").mean()), 3) if on.any() else None,
            "false_alarm_rate": round(float((pred[quiet] != "Benign").mean()), 3),
        })
        if K == 2 and L == 1:
            print("Train windows per stage:")
            print(pd.Series(ya[tr]).value_counts())
            print()
            print("Test windows per stage:")
            print(pd.Series(yt).value_counts())
            print()

        if L == 1:   # persistence = repeat the current stage (naive)
            rows.append({
                "K": K, "history_L": "persistence",
                "macro_F1": round(f1_score(yt, ct, average="macro", zero_division=0), 3),
                "onsets_in_test": int(on.sum()),
                "onset_recall": 0.0 if on.any() else None,
                "false_alarm_rate": 0.0,
            })

res = pd.DataFrame(rows)
print("Baseline results (time split: first 70% of each day = train, last 30% = test):")
print(res.to_string(index=False))
res.to_csv(r"D:\sih26153-attack-forecasting\results\baseline_results.csv", index=False)