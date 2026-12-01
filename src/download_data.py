from huggingface_hub import list_repo_files, hf_hub_download

REPO = "bencorn/CICIDS2017"
DEST = r"D:\sih26153-attack-forecasting\data\raw"

files = list_repo_files(REPO, repo_type="dataset")
print("Files in the repo:")
for f in files:
    print("  ", f)

# pick the labelled-flows zip (skip the huge PCAP files)
targets = [f for f in files if "GeneratedLabelledFlows" in f]
print("\nWill download:", targets)

for f in targets:
    path = hf_hub_download(REPO, f, repo_type="dataset", local_dir=DEST)
    print("Saved to:", path)