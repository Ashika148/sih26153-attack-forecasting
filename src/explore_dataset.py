import glob, os
import pandas as pd

RAW = r"D:\sih26153-attack-forecasting\data\raw\flows"
files = sorted(glob.glob(os.path.join(RAW, "*.csv")))
print("CSV files found:", len(files))

total, label_counts = 0, {}
for f in files:
    df = pd.read_csv(f, encoding="latin-1", low_memory=False)
    df.columns = df.columns.str.strip()
    total += len(df)
    print(f"{os.path.basename(f):60s} rows={len(df):>8,}  cols={df.shape[1]}")
    for lab, n in df["Label"].value_counts().items():
        label_counts[lab] = label_counts.get(lab, 0) + n
    last = df

print("\nTotal flows:", f"{total:,}")
print("\nLabel counts:")
summary = pd.Series(label_counts).sort_values(ascending=False)
print(summary)

print("\nColumns:")
print(list(last.columns))

os.makedirs(r"D:\sih26153-attack-forecasting\results", exist_ok=True)
summary.to_csv(r"D:\sih26153-attack-forecasting\results\label_counts.csv", header=["flows"])