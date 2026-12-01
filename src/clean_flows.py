import glob, os
import numpy as np
import pandas as pd

RAW = r"D:\sih26153-attack-forecasting\data\raw\flows"
OUT = r"D:\sih26153-attack-forecasting\data\processed"
os.makedirs(OUT, exist_ok=True)

# attack label -> MITRE ATT&CK stage
STAGE = {
    "BENIGN": "Benign",
    "PortScan": "Reconnaissance",
    "FTP-Patator": "Initial Access",
    "SSH-Patator": "Initial Access",
    "Web Attack Brute Force": "Initial Access",
    "Web Attack XSS": "Initial Access",
    "Web Attack Sql Injection": "Initial Access",
    "Heartbleed": "Initial Access",
    "Infiltration": "Initial Access",
    "Bot": "Command and Control",
    "DoS Hulk": "Impact",
    "DoS GoldenEye": "Impact",
    "DoS slowloris": "Impact",
    "DoS Slowhttptest": "Impact",
    "DDoS": "Impact",
}

META = ["Flow ID", "Source IP", "Source Port", "Destination IP",
        "Destination Port", "Protocol", "Timestamp", "Label", "stage", "file"]

stage_total = {}

for f in sorted(glob.glob(os.path.join(RAW, "*.csv"))):
    name = os.path.basename(f).split(".")[0]
    df = pd.read_csv(f, encoding="latin-1", low_memory=False)
    df.columns = df.columns.str.strip()
    df = df.drop(columns=["Fwd Header Length.1"], errors="ignore")

    # clean label text: remove odd characters, collapse spaces
    df["Label"] = (df["Label"].astype(str)
                   .str.replace(r"[^\w\s-]", "", regex=True)
                   .str.replace(r"\s+", " ", regex=True)
                   .str.strip())
    df["stage"] = df["Label"].map(STAGE).fillna("Unknown")

    # timestamps are day/month/year with no AM/PM, so hours 1-7 are really PM
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], dayfirst=True, errors="coerce")
    pm = df["Timestamp"].dt.hour < 8
    df.loc[pm, "Timestamp"] += pd.Timedelta(hours=12)

    # numeric features -> float32, replace inf with NaN, drop bad rows
    feat = [c for c in df.columns if c not in META]
    df[feat] = df[feat].apply(pd.to_numeric, errors="coerce").astype("float32")
    df[feat] = df[feat].replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna(subset=feat + ["Timestamp"])
    df["file"] = name
    df.to_parquet(os.path.join(OUT, name + ".parquet"), index=False)

    print(f"{name:55s} kept {len(df):>8,} / {before:>8,}   "
          f"{df['Timestamp'].min()} -> {df['Timestamp'].max()}")
    for k, v in df["stage"].value_counts().items():
        stage_total[k] = stage_total.get(k, 0) + v

print()
print("Flows per ATT&CK stage:")
print(pd.Series(stage_total).sort_values(ascending=False))
print()
print("Feature columns kept:", len(feat))