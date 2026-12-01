import pandas as pd

PATH = r"D:\sih26153-attack-forecasting\data\processed\src_windows.parquet"
S = pd.read_parquet(PATH).sort_values("win").reset_index(drop=True)
a = S[S["is_attack"]]

rows = []
for (day, ip), g in a.groupby(["day", "Source IP"]):
    g = g.sort_values("win")
    t = g["win"].reset_index(drop=True)
    st = g["stage"].reset_index(drop=True)
    ep = (t.diff() > pd.Timedelta(minutes=5)).cumsum()
    for e in ep.unique():
        m = ep == e
        start, end = t[m].min(), t[m].max()
        before = S[(S["Source IP"] == ip)
                   & (S["win"] >= start - pd.Timedelta(minutes=5))
                   & (S["win"] < start) & (~S["is_attack"])]
        rows.append({
            "day": day, "ip": ip, "stage": st[m].mode()[0],
            "start": start, "end": end, "attack_windows": int(m.sum()),
            "benign_before_5min": len(before),
        })

res = pd.DataFrame(rows).sort_values("start")
print(res.to_string(index=False))
print()
print("Episodes:", len(res))
print("Episodes with a benign window in the 5 min before:", int((res["benign_before_5min"] > 0).sum()))
print()
print(res.groupby("stage").agg(episodes=("ip", "size"),
      with_precursor=("benign_before_5min", lambda s: int((s > 0).sum()))))
res.to_csv(r"D:\sih26153-attack-forecasting\results\onsets.csv", index=False)