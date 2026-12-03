# AI-based Network Attack Forecasting from Network Traffic Data

Smart India Hackathon problem statement **SIH26153** (NTRO).

This project learns from recorded network traffic what attacks look like, maps each attack to a stage of the MITRE ATT&CK framework, and raises an alarm for any machine that behaves like an attacker. A Streamlit app shows the idea live: traffic flows to a company server, and when a source looks like an attacker the app rings an alarm, shows a pop-up, explains why, blocks the source and produces a report.

> **What it does and does not do.** The app **detects** attacks that are happening now. It does **not** forecast attacks on real data (see [Limits](#limits)).

---

## What the app does

| Page | What it shows |
|---|---|
| **Home** | The problem, the dataset, the attack-to-stage mapping and how the system works |
| **Live alarm replay** | Recorded traffic replayed minute by minute, with alarm, pop-up and a correct / false / missed scoreboard |
| **Protect a server** | A company server receiving traffic. A flagged source turns red, the alarm and siren sound, and the source is blocked at the firewall |
| **Live attack demo** | Press a button and a simulated outside attacker (port scan, flood or password guessing) starts attacking the server |
| **Blocked sources** | List of blocked sources with an **Unblock** button |
| **Report** | Results of the last run, with a PDF report and a CSV of the alerts |
| **Upload and analyse** | Give the app a flow CSV and it shows a risk timeline, flagged sources, predicted attack stage and flagged flows. Runs fully offline |
| **Forecasting results** | Results from simulated attack campaigns, clearly labelled as simulated |
| **Limits** | The honest limits of this work |

Every alarm comes with a plain-words reason, for example *"this source touched 996 different ports in one minute (normal sources: up to 6)"*. An alarm also shows a simulated email and SMS to the security team. **No real message is sent.**

## How it works

1. **Clean** the flow files: fix timestamps, drop broken rows, map each label to an attack stage.
2. **Group** the traffic into one row per source machine per minute.
3. **Measure** 10 numbers per row: number of flows, destinations, ports touched, packet sizes, SYN and RST flags and so on.
4. **Detect** with a random forest that scores every source machine. A high score raises the alarm.
5. **Explain** with a second model that names the likely attack stage, and with a comparison against what normal sources look like.

Attack labels are mapped to four stages (our own grouping, using stage names from MITRE ATT&CK):

| Stage | Attacks in the dataset |
|---|---|
| Reconnaissance | PortScan |
| Initial Access | FTP-Patator, SSH-Patator, web attacks, Infiltration, Heartbleed |
| Command and Control | Bot |
| Impact | DoS Hulk, GoldenEye, slowloris, Slowhttptest, DDoS |

---

## Dataset: CIC-IDS2017

A week of recorded traffic from a lab test company, 3 to 7 July 2017, made by the Canadian Institute for Cybersecurity (University of New Brunswick). Each row is one conversation between two computers, labelled normal or with an attack name. After cleaning, about 2.8 million conversations remain, of which about 80% are normal traffic.

### The dataset is NOT included in this repository

The raw files are several gigabytes, and GitHub rejects files over 100 MB. The folders `data/raw/` and `data/processed/` are listed in `.gitignore` on purpose. To run the project you must download the dataset yourself:

1. Download the **labelled flow CSV files** of CIC-IDS2017 from the official page: <https://www.unb.ca/cic/datasets/ids-2017.html>
2. Put the 8 CSV files in `data/raw/flows/`. The names look like `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`.
3. Run the cleaning script (see below). It creates the cleaned files in `data/processed/`.

### Other things that are not in the repository

- **`venv/`**: the Python virtual environment. Rebuild it with `requirements.txt` (see below).
- **Backup and patch files**: while the app was being built, backup copies of the app (`main_app.py.bak`, `.bak2` and so on) and one-time helper scripts (`patch_*.py`) were used on the developer's computer. They are not needed to run the project, so they are left out on purpose.
- **Python cache files** (`__pycache__/`, `*.pyc`).

---

## How to run it (Windows)

You need **Python 3.11** and about 5 GB of free disk space for the dataset.

```bash
# 1. Get the project
git clone https://github.com/Ashika148/sih26153-attack-forecasting.git
cd sih26153-attack-forecasting

# 2. Create and turn on a virtual environment
python -m venv venv
venv\Scripts\activate          # Git Bash: source venv/Scripts/activate

# 3. Install the packages
pip install -r requirements.txt

# 4. Put the 8 dataset CSV files in data/raw/flows/ (see above), then clean them
python src/clean_flows.py

# 5. Start the app
streamlit run app/main_app.py
```

Then open <http://localhost:8501> in your browser. Use forward slashes (`/`) in Git Bash and backslashes (`\`) in Command Prompt.

**Shortcut:** after step 4, double-click `Start_App.bat` in the project folder. It starts the app and opens the browser. It expects the `venv` folder to be inside the project folder.

**First run:** the first time you open a replay page, the app spends about a minute summarising the cleaned traffic. It saves the summary to `data/processed/src_minute_v2.parquet`, so later runs start fast.

**Sound:** browsers block sound until you click the page once. Click anywhere on the page, then start the replay.

## Settings you can change in the sidebar

- **Alarm threshold (risk):** how risky a source must look before the alarm rings. Raise it for fewer false alarms.
- **Minimum conversations in a minute to alarm** and **Alarm after this many risky minutes in a row:** two filters that cut false alarms.
- **Alarm length (seconds):** how long the siren plays.
- **How the detector is trained:** *Strict* leaves the whole replayed day out of training. *Leave only this file out* leaves out one file. *Demo* lets the detector see the replayed file, so the alarm rings clearly, but the score is **not a fair test**.
- **Auto-block** and **Keep blocked sources blocked:** simulated blocking.

---

## Project structure

```
app/
  main_app.py          The Streamlit app (all pages)
  walkthrough.py       Earlier step-by-step walkthrough app
src/
  clean_flows.py       Cleans the raw CSV files and maps labels to attack stages
results/               Result files from our experiments
paper_figures/         Scripts and figures for the paper
requirements.txt       Python packages
Start_App.bat          Double-click launcher for Windows
data/                  NOT in the repository (raw and processed data)
```

---

## Limits

Please read these before judging the results.

- **It is a lab simulation**, not a real company.
- **Almost all attacks come from one external address**, so there are very few independent attack starts. Early warning cannot be properly tested on this dataset.
- **Detection works per source machine.** Looking at one source at a time worked well within a day (ROC-AUC about 0.94 to 0.985 in our runs). Looking at the whole network at once worked poorly, because the attack is hidden among the normal traffic.
- **The forecasting results use simulated campaigns** built from real per-source traffic. They show what a model can learn if a warning signal exists. They are not evidence about real attackers.
- **Blocking is simulated** on recorded traffic. No real firewall is controlled.
- **The first minute of an attack always reaches the server**, because the detector must see it before it can raise the alarm.
- **Blocking a source also blocks its normal traffic.**
- **The Live attack demo is a simulation.** The attacker's traffic pattern is copied from real recorded attack minutes, and the detector has seen that kind of traffic in training. It shows how the alarm, pop-up and blocking behave. It is not a test of how well the detector finds new attacks.
- **Demo training mode** is not a fair test (see the sidebar settings).
- **Rare attack stages** (Reconnaissance, Command and Control) have few examples and are not learned well.
- The dataset has no mail-specific labels. It is generic company traffic (web, logins, file transfer).
- **The email and SMS alerts are simulated.** Nothing is sent.

## Future work

- Test on real multi-stage campaign data.
- A graph model of which machine talks to which, and packet-level features from the PCAP files.
- SHAP explanations for each alarm.

## Credits

Dataset: Sharafaldin, Lashkari and Ghorbani, *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*, ICISSP 2018. Attack stage names: MITRE ATT&CK.
