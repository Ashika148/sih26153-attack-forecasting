import zipfile, os, shutil

ZIP = r"D:\sih26153-attack-forecasting\data\raw\csvs\GeneratedLabelledFlows.zip"
OUT = r"D:\sih26153-attack-forecasting\data\raw\flows"

# start clean (removes any half-extracted files from the failed attempt)
if os.path.exists(OUT):
    shutil.rmtree(OUT)
os.makedirs(OUT)

with zipfile.ZipFile(ZIP) as z:
    for info in z.infolist():
        if info.is_dir() or not info.filename.lower().endswith(".csv"):
            continue
        name = os.path.basename(info.filename).strip()   # drop folder + stray spaces
        target = os.path.join(OUT, name)
        with z.open(info) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        print("Extracted:", name)

print("\nDone. Files in", OUT)
print(sorted(os.listdir(OUT)))