from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "paper_figures"

st.set_page_config(page_title="Attack-stage detection: review", layout="wide")

STEPS = [
    "Start",
    "1. Dataset",
    "2. Method and stages",
    "3. Whole network vs per source",
    "4. Detection on unseen data",
    "5. Forecasting (simulated)",
    "6. Limits",
]
if "step" not in st.session_state:
    st.session_state.step = STEPS[0]


def move(d):
    i = STEPS.index(st.session_state.step)
    st.session_state.step = STEPS[max(0, min(len(STEPS) - 1, i + d))]


def show_fig(name, caption):
    p = FIG / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"Figure file not found: paper_figures/{name}")


def read_csv(name, **kw):
    p = RES / name
    if not p.exists():
        st.warning(f"Result file not found: results/{name}")
        return None
    return pd.read_csv(p, **kw)


st.sidebar.title("Review steps")
st.sidebar.radio("Go to", STEPS, key="step")
step = st.session_state.step
idx = STEPS.index(step)
st.sidebar.progress(idx / (len(STEPS) - 1))
st.sidebar.caption(f"Step {idx} of {len(STEPS) - 1}")

if step == STEPS[0]:
    st.title("Finding attack stages in network traffic")
    st.write(
        "Results review for the project on the CIC-IDS2017 dataset, a week of "
        "recorded traffic from a lab test company. Use the buttons at the bottom "
        "or the menu on the left to move between steps."
    )
    a, b, c = st.columns(3)
    a.metric("Per-source ROC-AUC, within a day", "0.94 to 0.985")
    b.metric("Whole-network ROC-AUC", "0.52 to 0.81")
    c.metric("Forecast accuracy on stage changes", "about 0.22")

elif step == STEPS[1]:
    st.header("Step 1: The dataset")
    st.write(
        "Each row is one conversation between two computers, labelled normal or "
        "with an attack name. Counts below are raw labelled flows, before cleaning."
    )
    df = read_csv("label_counts.csv", header=None, names=["label", "count"],
                  encoding="latin-1")
    if df is not None:
        df["count"] = pd.to_numeric(df["count"], errors="coerce")
        df = df.dropna(subset=["label", "count"]).copy()
        df["count"] = df["count"].astype(int)
        df["label"] = (df["label"].astype(str)
                       .str.replace(r"[^\x00-\x7F]+", "-", regex=True).str.strip())
        df = df.sort_values("count", ascending=False)
        left, right = st.columns([1, 1])
        left.dataframe(df, hide_index=True, width="stretch")
        with right:
            show_fig("fig2_labels.png", "Flows per label (log scale)")
    show_fig("fig4_timeline.png", "Attack stages across the week")

elif step == STEPS[2]:
    st.header("Step 2: Method and attack stages")
    st.write(
        "Raw flows are cleaned, each attack label is mapped to a stage named in "
        "MITRE ATT&CK, traffic is grouped into one-minute windows, features are "
        "computed per source machine, and a model scores each window. The "
        "grouping of labels into stages is our own choice."
    )
    if (FIG / "fig1_pipeline.png").exists():
        show_fig("fig1_pipeline.png", "Pipeline overview")
    stages = pd.DataFrame({
        "Stage": ["Reconnaissance", "Initial Access", "Command and Control",
                  "Impact", "Benign"],
        "Labels": ["PortScan",
                   "FTP-Patator, SSH-Patator, web attacks, Infiltration, Heartbleed",
                   "Bot", "DoS (four kinds), DDoS", "BENIGN"],
        "Cleaned flows": [158804, 16059, 1956, 379737, 2271320],
    })
    st.dataframe(stages, hide_index=True, width="stretch")

elif step == STEPS[3]:
    st.header("Step 3: Whole network or one machine at a time")
    st.write(
        "Adding up all traffic in a minute hides a small attack inside normal "
        "traffic. Scoring each source machine separately keeps it visible."
    )
    wn = read_csv("nowcast2_results.csv")
    ps = read_csv("src_detect_results.csv")
    if wn is not None and ps is not None:
        ps = ps[ps["split"] == "blocked-in-day"].reset_index(drop=True)
        comp = pd.DataFrame({
            "Block": list(range(5)),
            "Per source ROC-AUC": ps["ROC_AUC"],
            "Whole network LR": wn["LR_ROC_AUC"],
            "Whole network RF": wn["RF_ROC_AUC"],
        }).set_index("Block")
        st.subheader("ROC-AUC by block")
        st.bar_chart(comp)
        st.dataframe(comp, width="stretch")
    st.caption(
        "Block 4 random forest scores 1.0 on only 21 attack minutes, so it is "
        "unstable. The two tests count different units, so compare ROC-AUC "
        "rather than PR-AUC."
    )
    show_fig("fig5_compare.png", "Whole network vs per source")

elif step == STEPS[4]:
    st.header("Step 4: Detection on unseen data")
    st.write(
        "Leave-day-out trains without one day and tests on it. Blocked-in-day "
        "tests one time block at a time."
    )
    r = read_csv("src_detect_results.csv")
    if r is not None:
        st.dataframe(r, hide_index=True, width="stretch")
    show_fig("fig6_scores.png", "Per-source detection scores")
    st.caption(
        "Friday is weakest (ROC-AUC 0.733). PR-AUC is modest because attacks "
        "are rare."
    )

elif step == STEPS[5]:
    st.header("Step 5: Forecasting on simulated campaigns")
    st.write(
        "Real data has too few independent attack starts, so 300 campaigns were "
        "simulated from real per-source windows. The mix is the chance that each "
        "of the 3 minutes before a stage change already looks like the next "
        "stage. Horizon K is 5 minutes."
    )
    mix = st.select_slider("Precursor mix", options=["0.0", "0.25", "0.5"],
                           value="0.5")
    f = read_csv(f"forecast2_mix{mix}.csv")
    if f is not None:
        b = f[f["task"].str.startswith("B")][["model", "acc_all", "acc_on_changes"]]
        c = f[f["task"].str.startswith("C")][["model", "acc"]]
        st.subheader("Predict the stage at t+5")
        st.dataframe(b, hide_index=True, width="stretch")
        st.subheader("Predict the next stage once a change is near")
        st.dataframe(c, hide_index=True, width="stretch")
    show_fig("fig7_forecast.png", "Forecasting results for all three mixes")
    st.caption(
        "The random forest only ties the fixed kill-chain rule, which is the "
        "order built into the simulator."
    )

else:
    st.header("Step 6: Limits and conclusions")
    st.write(
        "Per-source detection works. Whole-network detection is much weaker. "
        "Forecasting is weak and rests on simulated data."
    )
    st.warning(
        "- It is a lab simulation, not a real company.\n"
        "- Most attack episodes come from one external address, and the internal "
        "sources belong to one botnet and one infiltration event, so independent "
        "attack starts are few.\n"
        "- Forecasting results show what a precursor would add if one existed. "
        "They are not evidence of early warning on real attacks.\n"
        "- The history models are given the true stage of the previous five "
        "minutes, which a real detector would have to estimate.\n"
        "- Reconnaissance has 21 windows and Command and Control 125, so those "
        "stages are not learned well."
    )

st.divider()
back, nxt, _ = st.columns([1, 1, 6])
back.button("Back", on_click=move, args=(-1,), disabled=idx == 0)
nxt.button("Next", on_click=move, args=(1,), disabled=idx == len(STEPS) - 1,
           type="primary")
