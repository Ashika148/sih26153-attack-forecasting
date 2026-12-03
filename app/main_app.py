import io
import time
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

import warnings
warnings.filterwarnings("ignore", message="Only one class is present")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RAWDIR = ROOT / "data" / "raw" / "flows"
RES = ROOT / "results"
AGG_PATH = PROC / "src_minute_v2.parquet"

SCENARIOS = {
    "Friday afternoon: port scan": "Friday-WorkingHours-Afternoon-PortScan",
    "Friday afternoon: DDoS flood": "Friday-WorkingHours-Afternoon-DDos",
    "Tuesday: password guessing (FTP / SSH)": "Tuesday-WorkingHours",
    "Wednesday: DoS floods": "Wednesday-workingHours",
    "Thursday morning: web attacks": "Thursday-WorkingHours-Morning-WebAttacks",
    "Thursday afternoon: infiltration": "Thursday-WorkingHours-Afternoon-Infilteration",
    "Friday morning: botnet": "Friday-WorkingHours-Morning",
}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

STAGE = {
    "BENIGN": "Benign", "PortScan": "Reconnaissance",
    "FTP-Patator": "Initial Access", "SSH-Patator": "Initial Access",
    "Web Attack Brute Force": "Initial Access", "Web Attack XSS": "Initial Access",
    "Web Attack Sql Injection": "Initial Access", "Heartbleed": "Initial Access",
    "Infiltration": "Initial Access", "Bot": "Command and Control",
    "DoS Hulk": "Impact", "DoS GoldenEye": "Impact", "DoS slowloris": "Impact",
    "DoS Slowhttptest": "Impact", "DDoS": "Impact",
}
RAW_COLS = ["Timestamp", "Source IP", "Destination IP", "Destination Port", "Label",
            "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
            "Total Length of Fwd Packets", "SYN Flag Count", "RST Flag Count"]
NUM_COLS = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
            "Total Length of Fwd Packets", "SYN Flag Count", "RST Flag Count"]
NEED = ["Timestamp", "Source IP", "Destination IP", "Destination Port", "stage"] + NUM_COLS
FEATS = ["n_flows", "n_dst", "n_dport", "log_dur", "mean_fwd", "mean_bwd",
         "mean_len", "syn", "rst", "frac_small"]
ATTACK_MIN_FLOWS = 3

# ------------------------------------------------------------------ numbers from your own runs
LABEL_COUNTS = {
    "BENIGN": 2273097, "DoS Hulk": 231073, "PortScan": 158930, "DDoS": 128027,
    "DoS GoldenEye": 10293, "FTP-Patator": 7938, "SSH-Patator": 5897,
    "DoS slowloris": 5796, "DoS Slowhttptest": 5499, "Bot": 1966,
    "Web Attack Brute Force": 1507, "Web Attack XSS": 652, "Infiltration": 36,
    "Web Attack Sql Injection": 21, "Heartbleed": 11,
}
STAGE_FLOWS = {"Benign": 2271320, "Impact": 379737, "Reconnaissance": 158804,
               "Initial Access": 16059, "Command and Control": 1956}
TASK_A = {  # onset warning (PR_AUC, ROC_AUC); base rate 0.025
    "0.0": {"LogReg": (0.027, 0.529), "Random forest": (0.025, 0.504)},
    "0.25": {"LogReg": (0.179, 0.615), "Random forest": (0.226, 0.613)},
    "0.5": {"LogReg": (0.363, 0.712), "Random forest": (0.413, 0.700)},
}
TASK_B = {  # stage at t+5: (accuracy overall, accuracy on change rows)
    "0.0": {"Persistence": (0.690, 0.0), "LogReg features only": (0.655, 0.109),
            "LogReg features + stage history": (0.677, 0.042),
            "Random forest + stage history": (0.682, 0.021)},
    "0.25": {"Persistence": (0.690, 0.0), "LogReg features only": (0.692, 0.180),
             "LogReg features + stage history": (0.705, 0.146),
             "Random forest + stage history": (0.715, 0.127)},
    "0.5": {"Persistence": (0.690, 0.0), "LogReg features only": (0.721, 0.238),
            "LogReg features + stage history": (0.731, 0.215),
            "Random forest + stage history": (0.744, 0.217)},
}
TASK_C = {  # next stage given a change within 5 minutes
    "0.0": {"Kill-chain rule (ceiling)": 0.879, "LogReg features only": 0.827,
            "LogReg features + stage history": 0.864, "Random forest + stage history": 0.879},
    "0.25": {"Kill-chain rule (ceiling)": 0.879, "LogReg features only": 0.764,
             "LogReg features + stage history": 0.864, "Random forest + stage history": 0.879},
    "0.5": {"Kill-chain rule (ceiling)": 0.879, "LogReg features only": 0.763,
            "LogReg features + stage history": 0.863, "Random forest + stage history": 0.878},
}


# ------------------------------------------------------------------ data preparation
def clean_raw(df):
    """Turn a raw CIC-IDS2017 flow CSV into the cleaned form used everywhere."""
    df.columns = df.columns.str.strip()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], dayfirst=True, errors="coerce")
    pm = df["Timestamp"].dt.hour < 8                 # the file has no AM/PM
    df.loc[pm, "Timestamp"] += pd.Timedelta(hours=12)
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[NUM_COLS] = df[NUM_COLS].replace([np.inf, -np.inf], np.nan)
    df["Destination Port"] = pd.to_numeric(df["Destination Port"], errors="coerce")
    if "Label" in df.columns:
        lab = (df["Label"].astype(str).str.replace(r"[^\w\s-]", "", regex=True)
               .str.replace(r"\s+", " ", regex=True).str.strip())
        df["Label"] = lab
        df["stage"] = lab.map(STAGE)
        df.loc[df["stage"].isna() & (lab.str.upper() == "BENIGN"), "stage"] = "Benign"
        df["stage"] = df["stage"].fillna("Other")
        has_label = True
    else:
        df["Label"] = "unknown"
        df["stage"] = "Benign"
        has_label = False
    df = df.dropna(subset=["Timestamp", "Source IP", "Destination IP"] + NUM_COLS)
    return df, has_label


def aggregate_df(df):
    """One row per (minute, source machine) with the 10 features."""
    df = df.copy()
    df["minute"] = df["Timestamp"].dt.floor("1min")
    df["one"] = 1
    df["attack"] = (df["stage"] != "Benign").astype(int)
    df["small"] = ((df["Total Fwd Packets"] + df["Total Backward Packets"]) <= 2).astype(int)
    df["ldur"] = np.log1p(df["Flow Duration"].clip(lower=0))
    a = df.groupby(["minute", "Source IP"]).agg(
        n_flows=("one", "sum"),
        n_dst=("Destination IP", "nunique"),
        n_dport=("Destination Port", "nunique"),
        log_dur=("ldur", "mean"),
        mean_fwd=("Total Fwd Packets", "mean"),
        mean_bwd=("Total Backward Packets", "mean"),
        mean_len=("Total Length of Fwd Packets", "mean"),
        syn=("SYN Flag Count", "mean"),
        rst=("RST Flag Count", "mean"),
        frac_small=("small", "mean"),
        n_attack=("attack", "sum"),
    ).reset_index()
    att = df[df["stage"] != "Benign"]
    if len(att):
        cnt = att.groupby(["minute", "Source IP", "stage"]).size().reset_index(name="c")
        top = (cnt.sort_values("c").drop_duplicates(["minute", "Source IP"], keep="last")
               [["minute", "Source IP", "stage"]].rename(columns={"stage": "top_stage"}))
        a = a.merge(top, how="left", on=["minute", "Source IP"])
    else:
        a["top_stage"] = np.nan
    a["top_stage"] = a["top_stage"].fillna("Benign")
    a.loc[a["n_attack"] < ATTACK_MIN_FLOWS, "top_stage"] = "Benign"
    return a


@st.cache_data(show_spinner=False)
def load_agg():
    if AGG_PATH.exists():
        return pd.read_parquet(AGG_PATH)
    parts = []
    for stem in sorted(set(SCENARIOS.values())):
        p = PROC / f"{stem}.parquet"
        if p.exists():
            a = aggregate_df(pd.read_parquet(p, columns=NEED))
            a["file"] = stem
            a["day"] = stem.split("-")[0]
            parts.append(a)
    if not parts:
        return None
    agg = pd.concat(parts, ignore_index=True)
    agg.to_parquet(AGG_PATH, index=False)
    return agg


def X_of(df):
    return np.log1p(df[FEATS].fillna(0).clip(lower=0))


@st.cache_resource(show_spinner=False)
def train_models(hold_day):
    agg = load_agg()
    if hold_day == "None":
        tr = agg
    elif hold_day.startswith("FILE:"):
        tr = agg[agg["file"] != hold_day[5:]]
    else:
        tr = agg[agg["day"] != hold_day]
    y = (tr["n_attack"] >= ATTACK_MIN_FLOWS).to_numpy()
    det = RandomForestClassifier(n_estimators=150, min_samples_leaf=3,
                                 class_weight="balanced_subsample",
                                 n_jobs=-1, random_state=0).fit(X_of(tr), y)
    at = tr[tr["n_attack"] >= ATTACK_MIN_FLOWS]
    stg = None
    if at["top_stage"].nunique() >= 2:
        stg = RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                                     n_jobs=-1, random_state=0).fit(X_of(at), at["top_stage"])
    const = at["top_stage"].iloc[0] if len(at) else "Initial Access"
    return det, stg, const


def score_df(sc, hold_day):
    det, stg, const = train_models(hold_day)
    sc = sc.copy()
    X = X_of(sc)
    sc["prob"] = det.predict_proba(X)[:, 1]
    sc["stage_pred"] = stg.predict(X) if stg is not None else const
    sc["is_attack"] = sc["n_attack"] >= ATTACK_MIN_FLOWS
    return sc


@st.cache_data(show_spinner=False)
def score_scenario(stem, mode="none"):
    agg = load_agg()
    sc = agg[agg["file"] == stem]
    hold = {"day": stem.split("-")[0], "file": "FILE:" + stem, "none": "None"}[mode]
    return score_df(sc, hold).sort_values(
        ["minute", "prob"], ascending=[True, False]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_edges(stem):
    df = pd.read_parquet(PROC / f"{stem}.parquet",
                         columns=["Timestamp", "Source IP", "Destination IP", "stage"])
    df["minute"] = df["Timestamp"].dt.floor("1min")
    df["attack"] = (df["stage"] != "Benign").astype(int)
    return df.groupby(["minute", "Source IP", "Destination IP"]).agg(
        n=("attack", "size"), n_attack=("attack", "sum")).reset_index()


@st.cache_data(show_spinner=False)
def alarm_wav(variant=0, seconds=50):
    sr = 16000
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    tone = np.where((t * 3) % 1 < 0.5, np.sin(2 * np.pi * 900 * t), np.sin(2 * np.pi * 650 * t))
    pcm = (tone * 0.6 * 32767).astype(np.int16)
    pcm = np.concatenate([pcm, np.zeros(variant, dtype=np.int16)])  # makes each element unique
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


# ------------------------------------------------------------------ drawing
def draw_traffic(minute, edges_m, scores_m, thr):
    flagged = scores_m.loc[scores_m["prob"] >= thr, "Source IP"].tolist()
    by_flows = scores_m.sort_values("n_flows", ascending=False)["Source IP"].tolist()
    srcs = (flagged[:5] + [s for s in by_flows if s not in flagged])[:7]
    e = edges_m[edges_m["Source IP"].isin(srcs)]
    dsts = e.groupby("Destination IP")["n"].sum().sort_values(ascending=False).index.tolist()[:6]
    e = e[e["Destination IP"].isin(dsts)]
    ys = dict(zip(srcs, np.linspace(0.92, 0.08, max(len(srcs), 2))))
    yd = dict(zip(dsts, np.linspace(0.92, 0.08, max(len(dsts), 2))))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(0, 1.05)
    ax.axis("off")
    mx = max(e["n"].max(), 1) if len(e) else 1
    for _, r in e.iterrows():
        bad = r["Source IP"] in flagged
        ax.plot([0.12, 0.88], [ys[r["Source IP"]], yd[r["Destination IP"]]],
                lw=0.6 + 4 * np.sqrt(r["n"] / mx),
                color="#d62728" if bad else "#8b98a5", alpha=0.85, zorder=1)
    for s, y in ys.items():
        bad = s in flagged
        ax.scatter([0.12], [y], s=260, color="#d62728" if bad else "#2f7ed8", zorder=2)
        ax.text(0.08, y, s, ha="right", va="center", fontsize=10,
                color="#d62728" if bad else "#222222", fontweight="bold" if bad else "normal")
    for d, y in yd.items():
        ax.scatter([0.88], [y], s=260, color="#2a9d5c", marker="s", zorder=2)
        ax.text(0.92, y, d, ha="left", va="center", fontsize=10, color="#222222")
    ax.text(0.12, 1.02, "Source (sender)", ha="center", fontsize=11, fontweight="bold")
    ax.text(0.88, 1.02, "Destination (receiver)", ha="center", fontsize=11, fontweight="bold")
    ax.text(0.5, 0.0, f"Traffic during minute {minute:%H:%M}   (line thickness = number of flows)",
            ha="center", fontsize=9, color="#555555")
    return fig


def notify(msg):
    """Pop-up notification in the corner of the page."""
    try:
        st.toast(msg, icon="🚨", duration="long")
    except TypeError:
        st.toast(msg, icon="🚨")


@st.cache_data(show_spinner=False)
def benign_baseline():
    """What normal sources look like: the 95th percentile of each measure."""
    agg = load_agg()
    ok = agg[agg["n_attack"] == 0]
    return {f: float(ok[f].quantile(0.95))
            for f in ["n_flows", "n_dst", "n_dport", "frac_small", "syn"]}


def explain(row):
    """Say in words why a source-minute raised the alarm."""
    b = benign_baseline()
    why = []
    v = float(row["n_dport"])
    if v > max(b["n_dport"], 5):
        why.append((v / max(b["n_dport"], 1),
                    f"touched {v:.0f} different ports in one minute (normal sources: up to {b['n_dport']:.0f})"))
    v = float(row["n_flows"])
    if v > max(b["n_flows"], 20):
        why.append((v / max(b["n_flows"], 1),
                    f"sent {v:.0f} conversations in one minute (normal sources: up to {b['n_flows']:.0f})"))
    v = float(row["n_dst"])
    if v > max(b["n_dst"], 5):
        why.append((v / max(b["n_dst"], 1),
                    f"contacted {v:.0f} different machines (normal sources: up to {b['n_dst']:.0f})"))
    v = float(row["frac_small"])
    if v >= 0.7 and v > b["frac_small"]:
        why.append((v / max(b["frac_small"], 0.05),
                    f"{v:.0%} of its conversations were tiny (2 packets or fewer)"))
    v = float(row["syn"])
    if v > b["syn"] and v > 0:
        why.append((v / max(b["syn"], 0.05),
                    "an unusual number of connection-start (SYN) signals"))
    why.sort(key=lambda x: -x[0])
    if not why:
        return f"its overall traffic pattern is unlike normal sources (risk {float(row['prob_raw'] if 'prob_raw' in row else row['prob']):.0%})"
    return "this source " + "; ".join(t for _, t in why[:3])


def mock_email(r):
    """A simulated alert message. Nothing is really sent."""
    import textwrap
    why = textwrap.fill("Why: " + r["why"], width=78)
    return (
        "To: security-team@company.example\n"
        "From: attack-alarm@company.example\n"
        f"Subject: [ALERT] {r['source']} attacking {r['server']} ({r['stage']})\n\n"
        f"Time: {r['time']}\nSource: {r['source']}\nServer: {r['server']}\n"
        f"Likely stage: {r['stage']}\nRisk: {r['risk']}\nAction taken: {r['action']}\n"
        f"{why}\n\n"
        f"SMS: ALERT {r['time']} {r['source']} attacking {r['server']} ({r['stage']}). "
        f"{r['action'].capitalize()}.\n\n"
        "(SIMULATED. No real email or SMS was sent.)")


def build_report_pdf(rep):
    """One-page PDF summary of the last run (made with matplotlib, no extra install)."""
    import io, textwrap
    from matplotlib.backends.backend_pdf import PdfPages
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        y = [0.96]

        def line(text, size=10, bold=False, color="#222222", dy=0.022, x=0.07):
            if y[0] < 0.04:
                return
            fig.text(x, y[0], text, fontsize=size, va="top", color=color,
                     fontweight="bold" if bold else "normal")
            y[0] -= dy

        def para(text, width=92, size=9.5, x=0.07, color="#222222", maxlines=4):
            for ln in textwrap.wrap(text, width=width)[:maxlines]:
                line(ln, size, x=x, color=color, dy=0.019)

        line("Network attack alarm report", 20, True, dy=0.04)
        line("SIH26153: AI-based network attack forecasting (NTRO)", 11, color="#555555", dy=0.025)
        line(f"Generated {rep['made']:%d %b %Y, %H:%M}", 9, color="#555555", dy=0.04)
        line("Run details", 13, True, dy=0.03)
        for k, v in [("Page", rep["page"]), ("Scenario", rep["scenario"]),
                     ("Detector training", rep["mode"]),
                     ("Alarm threshold", f"{rep['thr']:.2f}"), ("Filters", rep["filters"]),
                     ("Auto-block", "on" if rep["auto"] else "off")]:
            para(f"{k}: {v}")
        y[0] -= 0.015
        line("Results", 13, True, dy=0.03)
        total = rep["reached"] + rep["stopped"]
        line(f"Minutes with an alarm: {rep['alarms']} of {rep['minutes']}", 10)
        line(f"Attack conversations that reached the server: {rep['reached']:,}", 10)
        line(f"Attack conversations blocked: {rep['stopped']:,}"
             + (f"  ({rep['stopped'] / total:.0%})" if total else ""), 10)
        line(f"Normal conversations wrongly blocked: {rep['collateral']:,}", 10, dy=0.035)
        line(f"Alerts ({len(rep['alerts'])})", 13, True, dy=0.03)
        if not rep["alerts"]:
            line("The alarm did not ring in this run.", 10)
        for r in rep["alerts"][:5]:
            line(f"{r['time']}   {r['source']}   {r['stage']}   risk {r['risk']}   {r['action']}",
                 10, True, dy=0.021)
            para("Why: " + r["why"], width=100, size=8.5, x=0.09, color="#444444", maxlines=3)
            y[0] -= 0.006
        if len(rep["alerts"]) > 5:
            line(f"... and {len(rep['alerts']) - 5} more alerts (see the CSV download).", 9)
        y[0] -= 0.02
        line("Honest notes", 13, True, dy=0.03)
        for t in ["The data is CIC-IDS2017, a lab simulation, not a real company.",
                  "Blocking is simulated on recorded traffic. No real firewall is controlled.",
                  "The first minute of an attack reaches the server before the alarm can ring.",
                  "This system detects attacks that are happening now. It does not forecast "
                  "attacks on real data.",
                  "Demo mode lets the detector see the replayed file, so scores are not a fair test."]:
            para("- " + t, width=100, size=9)
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()


def page_report():
    st.title("Report")
    rep = st.session_state.get("report")
    if not rep:
        st.info("No results yet. Run Protect a server or Live attack demo first, then come back here.")
        return
    st.caption(f"Last run: {rep['page']}, {rep['scenario']}, made {rep['made']:%H:%M}.")
    total = rep["reached"] + rep["stopped"]
    a, b, c, d = st.columns(4)
    a.metric("Minutes with an alarm", f"{rep['alarms']} of {rep['minutes']}")
    b.metric("Attack conversations blocked", "n/a" if total == 0 else f"{rep['stopped'] / total:.0%}")
    c.metric("Attack reached the server", f"{rep['reached']:,}")
    d.metric("Normal wrongly blocked", f"{rep['collateral']:,}")
    st.subheader("Alerts")
    alerts = pd.DataFrame(rep["alerts"])
    if alerts.empty:
        st.info("The alarm did not ring in this run.")
    else:
        st.dataframe(alerts, hide_index=True, width="stretch")
        st.markdown("**Simulated message to the security team (last alert)**")
        st.code(mock_email(rep["alerts"][-1]), language=None)
    st.download_button("Download report (PDF)", build_report_pdf(rep),
                       file_name="attack_alarm_report.pdf", mime="application/pdf")
    if not alerts.empty:
        st.download_button("Download alerts (CSV)", alerts.to_csv(index=False).encode(),
                           file_name="alerts.csv", mime="text/csv")


def add_to_blocklist(rec):
    """Remember a source that was blocked after an alarm (simulated firewall)."""
    bl = st.session_state.setdefault("blocklist", {})
    bl[rec["source"]] = dict(source=rec["source"], server=rec["server"], blocked_at=rec["time"],
                             stage=rec["stage"], risk=rec["risk"], why=rec["why"])


def page_blocklist():
    st.title("Blocked sources")
    st.caption("Sources the simulated firewall blocked after an alarm. No real firewall is touched. "
               "Tick 'Keep blocked sources blocked' in the sidebar of a replay page to start the "
               "next run with these sources already blocked.")
    bl = st.session_state.get("blocklist", {})
    if not bl:
        st.info("Nothing is blocked yet. Run Protect a server or Live attack demo with "
                "Auto-block ticked, then come back here.")
        return
    st.metric("Blocked sources", len(bl))
    head = st.columns([3, 2, 2, 2, 2])
    for c, t in zip(head, ["Source", "Likely stage", "Blocked at", "Risk", ""]):
        c.markdown(f"**{t}**")
    for ip, r in list(bl.items()):
        c = st.columns([3, 2, 2, 2, 2])
        c[0].write(ip)
        c[1].write(r["stage"])
        c[2].write(r["blocked_at"])
        c[3].write(r["risk"])
        if c[4].button("Unblock", key=f"unb_{ip}"):
            del bl[ip]
            st.rerun()
    with st.expander("Why each source was blocked"):
        for ip, r in bl.items():
            st.markdown(f"**{ip}** (server {r['server']}): {r['why']}")
    st.warning("Blocking a source also blocks its normal traffic. Check a source before you "
               "leave it blocked.")
    if st.button("Unblock all", key="unb_all"):
        st.session_state["blocklist"] = {}
        st.rerun()


def filter_alarms(scores, thr):
    """Fewer false alarms: a source must send enough conversations, and stay risky for
    several minutes in a row, before it may raise the alarm."""
    min_flows = st.sidebar.slider(
        "Minimum conversations in a minute to alarm", 1, 200, 10, 1, key="min_flows",
        help="A source that sends fewer conversations than this in one minute cannot raise "
             "the alarm. Raise it to cut false alarms. Very small attacks may be missed.")
    k = st.sidebar.slider(
        "Alarm after this many risky minutes in a row", 1, 5, 1, 1, key="streak_k",
        help="1 = alarm at once. 2 or 3 = fewer false alarms, but the alarm comes later.")
    s = scores.copy()
    s["prob_raw"] = s["prob"]
    hit = (s["prob_raw"] >= thr) & (s["n_flows"] >= min_flows)
    order = s.sort_values(["Source IP", "minute"]).index
    h = hit.loc[order]
    ip = s.loc[order, "Source IP"]
    mn = s.loc[order, "minute"]
    cont = (h & h.shift(fill_value=False) & (ip == ip.shift())
            & ((mn - mn.shift()) == pd.Timedelta(minutes=1)))
    run_id = (~cont).cumsum()
    streak = h.groupby(run_id).cumcount() + 1
    ok = (h & (streak >= k)).reindex(s.index).fillna(False)
    s["prob"] = np.where(ok, s["prob_raw"], np.minimum(s["prob_raw"], thr - 0.01))
    return s


def pick_train_mode():
    opts = {
        "Strict: leave this whole day out": "day",
        "Leave only this file out": "file",
        "Demo: include this file (not a fair test)": "none",
    }
    label = st.sidebar.selectbox(
        "How the detector is trained", list(opts), index=2, key="train_mode",
        help="Strict is the honest test, but it can miss attack types never seen on other days "
             "(for example Friday has the only port scan, DDoS and botnet). Demo trains on the "
             "replayed file too, so the alarm will ring, but the score is not a fair test.")
    if opts[label] == "none":
        st.sidebar.caption("Demo mode: the detector has seen this file. Say so in your video.")
    return opts[label]


def need_data():
    if not any((PROC / f"{s}.parquet").exists() for s in SCENARIOS.values()):
        st.error("No cleaned flow files found in data/processed. Run clean_flows.py first.")
        return False
    return True


# ------------------------------------------------------------------ pages
def page_home():
    st.title("AI-based Network Attack Forecasting from Network Traffic Data")
    st.caption("Smart India Hackathon problem statement SIH26153, NTRO")
    st.write(
        "Most security tools raise an alarm only after an attack has started. This project "
        "learns from recorded network traffic what attacks look like, maps them to stages of an "
        "attack (MITRE ATT&CK), and raises an alarm for any machine that behaves like an attacker."
    )
    st.subheader("Dataset: CIC-IDS2017")
    st.write(
        "A week of recorded traffic from a lab test company (3 to 7 July 2017). Each row is one "
        "conversation between two computers, with 85 columns, labelled normal or with an attack "
        "name by the researchers who ran the attacks."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Daily files", 8)
    c2.metric("Usable conversations", f"{sum(STAGE_FLOWS.values()):,}")
    c3.metric("Normal traffic", f"{STAGE_FLOWS['Benign'] / sum(STAGE_FLOWS.values()):.0%}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Rows per label (raw, before cleaning)**")
        lab = pd.DataFrame({"Label": list(LABEL_COUNTS), "Rows": list(LABEL_COUNTS.values())})
        st.dataframe(lab, hide_index=True, width="stretch")
    with right:
        st.markdown("**Attack labels, without normal traffic**")
        att = lab[lab["Label"] != "BENIGN"].set_index("Label")
        st.bar_chart(att, horizontal=True)
    st.subheader("Attack labels mapped to stages")
    st.dataframe(pd.DataFrame({
        "Stage": ["Reconnaissance", "Initial Access", "Command and Control", "Impact", "Benign"],
        "Attacks in the dataset": [
            "PortScan", "FTP-Patator, SSH-Patator, web attacks, Infiltration, Heartbleed",
            "Bot (botnet)", "DoS Hulk, GoldenEye, slowloris, Slowhttptest, DDoS", "BENIGN"],
        "Cleaned conversations": [STAGE_FLOWS["Reconnaissance"], STAGE_FLOWS["Initial Access"],
                                  STAGE_FLOWS["Command and Control"], STAGE_FLOWS["Impact"],
                                  STAGE_FLOWS["Benign"]],
    }), hide_index=True, width="stretch")
    st.caption("The grouping of labels into stages is our own choice, using stage names from MITRE ATT&CK.")
    st.subheader("How the system works")
    cols = st.columns(5)
    steps = [("1. Clean", "Fix timestamps, drop broken rows, map labels to stages"),
             ("2. Group", "One row per source machine per minute"),
             ("3. Measure", "10 numbers per row: flows, ports touched, packets, flags"),
             ("4. Detect", "A random forest scores each source. High score means alarm."),
             ("5. Explain", "A second model names the likely attack stage")]
    for col, (t, d) in zip(cols, steps):
        col.markdown(f"**{t}**")
        col.caption(d)
    st.info("Use the menu on the left: replay a recorded attack, protect a server with alarm and blocking, "
            "analyse your own file, or read the forecasting results.")


def page_replay():
    st.title("Live alarm replay")
    st.caption("Recorded traffic is replayed minute by minute. A detector that has never seen that "
               "day scores every source machine, and an alarm rings when one looks like an attacker.")
    if not need_data():
        return
    scenario = st.sidebar.selectbox("Scenario (recorded attack)", list(SCENARIOS), key="sc")
    thr = st.sidebar.slider("Alarm threshold (risk)", 0.10, 0.95, 0.50, 0.05, key="thr_rp",
                            help="A source at or above this risk raises the alarm.")
    delay = st.sidebar.slider("Seconds per minute of traffic", 0.05, 2.0, 0.6, 0.05, key="dl")
    sound = st.sidebar.checkbox("Alarm sound", value=True, key="snd")
    siren_len = st.sidebar.slider("Alarm length (seconds)", 5, 60, 50, 5, key="siren_rp")
    st.sidebar.caption("If you hear no sound, click anywhere on the page once and press Start again.")

    stem = SCENARIOS[scenario]
    if not (PROC / f"{stem}.parquet").exists():
        st.error(f"File not found: data/processed/{stem}.parquet")
        return
    with st.spinner("First run only: summarising the traffic (about a minute)..."):
        load_agg()
    mode = pick_train_mode()
    with st.spinner("Training the detector..."):
        scores = score_scenario(stem, mode)
    scores = filter_alarms(scores, thr)
    edges = load_edges(stem)
    hold_day = stem.split("-")[0]

    minutes = sorted(scores["minute"].unique())
    att_pos = [i for i, m in enumerate(minutes) if scores.loc[scores["minute"] == m, "is_attack"].any()]
    if att_pos:
        s0 = max(att_pos[0] - 8, 0)
        e0 = min(att_pos[-1] + 6, s0 + 90, len(minutes))
    else:
        s0, e0 = 0, min(40, len(minutes))
    play = minutes[s0:e0]

    try:
        if scores["is_attack"].nunique() == 2:
            st.sidebar.metric("ROC-AUC on this scenario",
                              f"{roc_auc_score(scores['is_attack'], scores['prob_raw']):.3f}",
                              help="Depends on the training choice in the sidebar.")
    except Exception:
        pass

    left, right = st.columns([3, 2])
    with right:
        st.subheader("Status")
        status_ph = st.empty()
        audio_ph = st.empty()
        m1, m2, m3 = st.columns(3)
        c_ok, c_fp, c_fn = m1.empty(), m2.empty(), m3.empty()
        st.subheader("Top sources this minute")
        table_ph = st.empty()
    with left:
        graph_ph = st.empty()

    status_ph.info("Press Start. See the training choice in the sidebar.")
    c_ok.metric("Correct alarms", 0)
    c_fp.metric("False alarms", 0)
    c_fn.metric("Missed", 0)
    if play:
        first = play[min(max(att_pos[0] - s0, 0), len(play) - 1)] if att_pos else play[0]
        fig = draw_traffic(first, edges[edges["minute"] == first],
                           scores[scores["minute"] == first], thr)
        graph_ph.pyplot(fig)
        plt.close(fig)

    if st.button("Start replay", type="primary", key="go"):
        tp = fp = fn = alarms = 0
        siren_on = False
        alerted = set()
        for m in play:
            g = scores[scores["minute"] == m]
            flagged = set(g.loc[g["prob"] >= thr, "Source IP"])
            truth = set(g.loc[g["is_attack"], "Source IP"])
            tp += len(flagged & truth)
            fp += len(flagged - truth)
            fn += len(truth - flagged)
            fig = draw_traffic(m, edges[edges["minute"] == m], g, thr)
            graph_ph.pyplot(fig)
            plt.close(fig)
            if flagged:
                alarms += 1
                top = g[g["Source IP"].isin(flagged)].iloc[0]
                status_ph.error(f"ALARM at {m:%H:%M}: {top['Source IP']} looks like "
                                f"{top['stage_pred']}\n\n**Why:** {explain(top)}")
                if sound and not siren_on:
                    siren_on = True
                    audio_ph.audio(alarm_wav(int(time.time()) % 1000, siren_len),
                                   format="audio/wav", autoplay=True)
                for s in flagged:
                    if s not in alerted:
                        alerted.add(s)
                        notify(f"ALERT {m:%H:%M}: {s} looks like an attacker "
                               f"({g.loc[g['Source IP'] == s, 'stage_pred'].iloc[0]})")
            else:
                status_ph.success(f"{m:%H:%M}  Normal traffic (highest risk {g['prob'].max():.0%})")
            t5 = g.head(5).copy()
            t5["Risk"] = (t5["prob"] * 100).round(0).astype(int).astype(str) + "%"
            t5["Dataset label"] = np.where(t5["is_attack"], "attack", "normal")
            table_ph.dataframe(
                t5[["Source IP", "n_flows", "n_dport", "Risk", "Dataset label"]].rename(
                    columns={"n_flows": "Flows", "n_dport": "Ports touched"}),
                hide_index=True, width="stretch")
            c_ok.metric("Correct alarms", tp)
            c_fp.metric("False alarms", fp)
            c_fn.metric("Missed", fn)
            time.sleep(delay)
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        status_ph.info(f"Replay finished. The alarm rang in {alarms} of {len(play)} minutes.")
        st.subheader("Result of this replay")
        r1, r2 = st.columns(2)
        r1.metric("Precision (alarms that were real)", "n/a" if np.isnan(prec) else f"{prec:.0%}")
        r2.metric("Recall (attack sources caught)", "n/a" if np.isnan(rec) else f"{rec:.0%}")
        st.caption("'Dataset label' is the researchers' answer and is never shown to the detector. "
                   "This page detects an attack that is happening now. It does not forecast one.")


def page_upload():
    st.title("Upload and analyse a traffic file")
    st.caption("Give the app a flow CSV in CIC-IDS2017 format. It scores every source machine "
               "minute by minute and shows the risk timeline, flagged sources, flagged flows and "
               "the likely attack stage. Everything runs on this computer, with no internet.")
    if not need_data():
        return
    mode = st.radio("Where is the file?", ["Pick a file from data/raw/flows", "Upload a CSV"],
                    horizontal=True, key="mode")
    src, name = None, ""
    if mode.startswith("Pick"):
        files = sorted(RAWDIR.glob("*.csv")) if RAWDIR.exists() else []
        if not files:
            st.warning("No CSV files in data/raw/flows. Use the upload option instead.")
        else:
            pick = st.selectbox("Flow file", [f.name for f in files], key="pick")
            src, name = RAWDIR / pick, pick
    else:
        up = st.file_uploader("Flow CSV", type=["csv"], key="upl")
        if up is not None:
            src, name = up, up.name
    auto = next((d for d in DAYS if name.startswith(d)), "None")
    hold = st.selectbox(
        "Day to leave out of the detector's training", ["None"] + DAYS,
        index=(["None"] + DAYS).index(auto), key="hold",
        help="If your file is one of the dataset days, leave that day out, so the detector has "
             "never seen it. This is chosen automatically from the file name.")
    if st.button("Analyse", type="primary", key="an") and src is not None:
        with st.spinner("Reading and cleaning the file..."):
            raw = pd.read_csv(src, encoding="latin-1", low_memory=False,
                              usecols=lambda c: c.strip() in RAW_COLS)
            df, has_label = clean_raw(raw)
        if df.empty:
            st.error("No usable rows. Check that this is a CIC-IDS2017 flow CSV.")
            return
        with st.spinner("Summarising per source machine and scoring..."):
            load_agg()
            sc = score_df(aggregate_df(df), hold)
        df["minute"] = df["Timestamp"].dt.floor("1min")
        st.session_state["up"] = dict(sc=sc, flows=df[["minute", "Timestamp", "Source IP", "Destination IP",
                                                       "Destination Port", "Label"]],
                                      has_label=has_label, name=name, hold=hold, n=len(df))
    if "up" not in st.session_state:
        st.info("Choose a file and press Analyse.")
        return

    u = st.session_state["up"]
    sc, flows, has_label = u["sc"], u["flows"], u["has_label"]
    st.markdown(f"**File:** {u['name']}   |   detector trained without: {u['hold']}")
    thr = st.slider("Alarm threshold (risk)", 0.10, 0.95, 0.50, 0.05, key="thr_up")
    flagged = sc[sc["prob"] >= thr]

    a, b, c, d = st.columns(4)
    a.metric("Conversations analysed", f"{u['n']:,}")
    b.metric("Source-minutes scored", f"{len(sc):,}")
    c.metric("Minutes with an alarm", flagged["minute"].nunique())
    d.metric("Sources flagged", flagged["Source IP"].nunique())

    st.subheader("Risk timeline")
    per_min = sc.groupby("minute").agg(risk=("prob", "max"), truth=("is_attack", "any"))
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(per_min.index, per_min["risk"], color="#d62728", lw=1.6, label="highest source risk")
    ax.axhline(thr, ls="--", color="#555555", lw=1, label="alarm threshold")
    if has_label and per_min["truth"].any():
        ax.fill_between(per_min.index, 0, 1, where=per_min["truth"].to_numpy(),
                        transform=ax.get_xaxis_transform(), color="#f4b183", alpha=0.4,
                        step="mid", label="attack (dataset label)")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("risk")
    ax.legend(loc="upper left", fontsize=8)
    fig.autofmt_xdate()
    st.pyplot(fig)
    plt.close(fig)

    if flagged.empty:
        st.success("No source crossed the threshold. Try lowering it.")
    else:
        st.subheader("Flagged source machines")
        summ = flagged.groupby("Source IP").agg(
            first_alarm=("minute", "min"), last_alarm=("minute", "max"),
            minutes_flagged=("minute", "nunique"), max_risk=("prob", "max"),
            ports_touched=("n_dport", "max"),
            predicted_stage=("stage_pred", lambda s: s.value_counts().index[0]),
            true_label=("top_stage", lambda s: s[s != "Benign"].value_counts().index[0]
                        if (s != "Benign").any() else "normal"),
        ).sort_values("max_risk", ascending=False).reset_index()
        summ["max_risk"] = (summ["max_risk"] * 100).round(0).astype(int).astype(str) + "%"
        if not has_label:
            summ = summ.drop(columns="true_label")
        else:
            summ = summ.rename(columns={"true_label": "dataset_stage"})
        st.dataframe(summ, hide_index=True, width="stretch")

        st.subheader("Predicted attack stage per minute")
        st.bar_chart(flagged.groupby("stage_pred")["minute"].nunique().rename("minutes flagged"))

        st.subheader("Flagged flows")
        idx = pd.MultiIndex.from_frame(flows[["minute", "Source IP"]])
        keys = pd.MultiIndex.from_frame(flagged[["minute", "Source IP"]])
        ff = flows[idx.isin(keys)].drop(columns="minute")
        st.caption(f"{len(ff):,} conversations belong to flagged source-minutes. First 500 shown.")
        st.dataframe(ff.head(500), hide_index=True, width="stretch")
        out = flagged[["minute", "Source IP", "prob", "stage_pred", "n_flows", "n_dport"]]
        st.download_button("Download alerts as CSV", out.to_csv(index=False).encode(),
                           file_name="alerts.csv", mime="text/csv")

    if has_label:
        tp = int((sc["is_attack"] & (sc["prob"] >= thr)).sum())
        fp = int((~sc["is_attack"] & (sc["prob"] >= thr)).sum())
        fn = int((sc["is_attack"] & (sc["prob"] < thr)).sum())
        st.subheader("Check against the dataset labels")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Correct alarms", tp)
        e2.metric("False alarms", fp)
        e3.metric("Missed", fn)
        try:
            e4.metric("ROC-AUC", f"{roc_auc_score(sc['is_attack'], sc['prob']):.3f}")
        except ValueError:
            e4.metric("ROC-AUC", "n/a")
        st.caption("Counts are per source machine per minute. The labels are never shown to the detector.")
    else:
        st.caption("This file has no Label column, so there is nothing to check the alarms against.")


def page_forecast():
    st.title("Forecasting results (simulated campaigns)")
    st.warning("These results come from 300 simulated attack campaigns that were built from real "
               "per-source traffic. They show what a model can learn if a warning signal exists. "
               "They are not evidence about real attackers.")
    st.write(
        "The real dataset has too few independent attack starts to test forecasting, so campaigns "
        "were simulated. The **precursor mix** is the chance that each of the 3 minutes before a "
        "stage change already looks like the next stage. The forecast horizon is 5 minutes."
    )
    mix = st.select_slider("Precursor mix", options=["0.0", "0.25", "0.5"], value="0.5", key="mix")
    st.caption("Mix 0.0 is the control: with no precursor signal, the models should score at chance.")

    st.subheader("A. Early warning: will an attack start within 5 minutes?")
    a = pd.DataFrame({"Model": list(TASK_A[mix]),
                      "PR-AUC": [v[0] for v in TASK_A[mix].values()],
                      "ROC-AUC": [v[1] for v in TASK_A[mix].values()]})
    st.dataframe(a, hide_index=True, width="stretch")
    st.caption("Random guessing gives PR-AUC 0.025 and ROC-AUC 0.5.")
    chart = pd.DataFrame({m: {k: TASK_A[k][m][0] for k in TASK_A} for m in ["LogReg", "Random forest"]})
    chart.index.name = "precursor mix"
    st.bar_chart(chart)

    st.subheader("B. Which stage will a machine be in at t+5?")
    b = pd.DataFrame({"Model": list(TASK_B[mix]),
                      "Accuracy, all rows": [v[0] for v in TASK_B[mix].values()],
                      "Accuracy, rows where the stage changes": [v[1] for v in TASK_B[mix].values()]})
    st.dataframe(b, hide_index=True, width="stretch")
    st.caption("Persistence (repeat the current stage) never predicts a change. "
               "The exact minute a stage changes is hard to predict here.")

    st.subheader("C. Which stage comes next, given a change is coming?")
    c = pd.DataFrame({"Model": list(TASK_C[mix]), "Accuracy": list(TASK_C[mix].values())})
    st.dataframe(c, hide_index=True, width="stretch")
    st.caption("The random forest matches the kill-chain order built into the simulator, "
               "so the order of stages is learnable.")
    st.caption("Numbers are taken from results/forecast_mix*.csv and results/forecast2_mix*.csv.")


def page_limits():
    st.title("Limits and honest conclusions")
    st.success("What works: scoring each source machine separately detects attacks that are "
               "happening now, because a machine that scans or floods looks different from a "
               "normal one.")
    st.warning(
        "- It is a **lab simulation**, not a real company.\n"
        "- Almost all attacks come from **one external address**, so there are very few independent "
        "attack starts. Early warning cannot be properly tested on this dataset.\n"
        "- The forecasting results rest on **simulated campaigns**. They show what a precursor "
        "signal would add if one existed, not that real attackers give one.\n"
        "- The app **detects** attacks that are happening now. It does **not** forecast attacks on "
        "real data.\n"
        "- Attack stages with few examples (Reconnaissance, Command and Control) are not learned well.\n"
        "- Timestamps in this dataset have only one-minute resolution, so finer timing is not available.\n"
        "- The detector may miss or falsely flag machines on days it has not seen.")
    st.subheader("Future work")
    st.write(
        "- Test on real multi-stage campaign data.\n"
        "- A graph model of which machine talks to which, and packet-level features from the PCAP files.\n"
        "- SHAP explanations for each alarm.")


def draw_server(minute, e, g, thr, dest, blocked):
    """Sources on the left, a firewall bar, and the protected server on the right."""
    risk = g.set_index("Source IP")["prob"].to_dict()
    per = e.groupby("Source IP").agg(n=("n", "sum"), na=("n_attack", "sum")).reset_index()
    per["risk"] = per["Source IP"].map(risk).fillna(0.0)
    per["flag"] = per["risk"] >= thr
    per = per.sort_values(["flag", "n"], ascending=[False, False]).head(8)
    ys = dict(zip(per["Source IP"], np.linspace(0.9, 0.1, max(len(per), 2))))
    live_alarm = any(r.flag and r["Source IP"] not in blocked for _, r in per.iterrows())
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(0, 1.05)
    ax.axis("off")
    mx = max(per["n"].max(), 1) if len(per) else 1
    for _, r in per.iterrows():
        src, y = r["Source IP"], ys[r["Source IP"]]
        lw = 0.6 + 4 * np.sqrt(r["n"] / mx)
        if src in blocked:
            ax.plot([0.12, 0.62], [y, y + (0.5 - y) * 0.45], lw=lw, color="#999999", ls="--", alpha=0.8, zorder=1)
            ax.text(0.62, y + (0.5 - y) * 0.45, "X", color="#d62728", fontsize=14,
                    fontweight="bold", ha="center", va="center", zorder=3)
        else:
            ax.plot([0.12, 0.88], [y, 0.5], lw=lw,
                    color="#d62728" if r["flag"] else "#8b98a5", alpha=0.85, zorder=1)
        col = "#999999" if src in blocked else ("#d62728" if r["flag"] else "#2f7ed8")
        ax.scatter([0.12], [y], s=260, color=col, zorder=2)
        ax.text(0.08, y, src, ha="right", va="center", fontsize=10, color=col if r["flag"] or src in blocked else "#222222",
                fontweight="bold" if r["flag"] else "normal")
    ax.plot([0.62, 0.62], [0.04, 0.96], lw=7, color="#d62728" if live_alarm else "#2a9d5c", zorder=0, alpha=0.5)
    ax.text(0.62, 0.99, "firewall", ha="center", fontsize=9, color="#555555")
    ax.scatter([0.88], [0.5], s=1400, marker="s", color="#d62728" if live_alarm else "#2a9d5c", zorder=2)
    ax.text(0.88, 0.5, "SERVER", ha="center", va="center", fontsize=9, color="white", fontweight="bold", zorder=3)
    ax.text(0.88, 0.36, dest, ha="center", fontsize=10)
    ax.text(0.12, 1.02, "Incoming sources", ha="center", fontsize=11, fontweight="bold")
    ax.text(0.5, 0.0, f"Traffic to the server during minute {minute:%H:%M}", ha="center", fontsize=9, color="#555555")
    return fig


def page_server():
    st.title("Protect a server: company view")
    st.caption("A company server receives traffic all day (mail, web, logins). Most of it is normal. "
               "When an incoming source behaves like an attacker, the server raises a notification "
               "and an alarm, and the source can be blocked at the firewall. Blocking is simulated "
               "on the recorded traffic, so no real firewall is touched.")
    if not need_data():
        return
    scenario = st.sidebar.selectbox("Scenario (recorded attack)", list(SCENARIOS), key="sv_sc")
    thr = st.sidebar.slider("Alarm threshold (risk)", 0.10, 0.95, 0.50, 0.05, key="sv_thr")
    delay = st.sidebar.slider("Seconds per minute of traffic", 0.05, 2.0, 0.7, 0.05, key="sv_dl")
    sound = st.sidebar.checkbox("Alarm sound", value=True, key="sv_snd")
    siren_len = st.sidebar.slider("Alarm length (seconds)", 5, 60, 50, 5, key="siren_sv")
    send_msg = st.sidebar.checkbox("Send alert message to security team (simulated)",
                                   value=True, key="sv_msg")
    use_blocklist = st.sidebar.checkbox(
        "Keep blocked sources blocked (use saved block list)", value=False, key="sv_bl",
        help="Sources blocked in earlier runs start this run already blocked. Turn this off "
             "to see the alarm ring again for the same attacker.")
    auto = st.sidebar.checkbox("Auto-block flagged sources", value=True, key="sv_auto",
                               help="A flagged source is blocked from the next minute on.")
    stem = SCENARIOS[scenario]
    if not (PROC / f"{stem}.parquet").exists():
        st.error(f"File not found: data/processed/{stem}.parquet")
        return
    with st.spinner("First run only: summarising the traffic (about a minute)..."):
        load_agg()
    mode = pick_train_mode()
    with st.spinner("Training the detector..."):
        scores = score_scenario(stem, mode)
    scores = filter_alarms(scores, thr)
    edges = load_edges(stem)
    dtot = edges.groupby("Destination IP").agg(n=("n", "sum"), na=("n_attack", "sum")).sort_values(
        ["na", "n"], ascending=False)
    dest = st.sidebar.selectbox("Server to protect (destination)", dtot.index.tolist()[:8], key="sv_dest",
                                help="Servers are listed by how many attack conversations they receive.")
    ed = edges[edges["Destination IP"] == dest]
    mins = sorted(ed["minute"].unique())
    att = [i for i, m in enumerate(mins) if ed.loc[ed["minute"] == m, "n_attack"].sum() > 0]
    if att:
        s0 = max(att[0] - 8, 0)
        e0 = min(att[-1] + 6, s0 + 90, len(mins))
    else:
        s0, e0 = 0, min(40, len(mins))
    play = mins[s0:e0]
    first_attack = mins[att[0]] if att else None

    left, right = st.columns([3, 2])
    with right:
        st.subheader(f"Server {dest}")
        status_ph = st.empty()
        audio_ph = st.empty()
        k1, k2, k3 = st.columns(3)
        c_reach, c_stop, c_coll = k1.empty(), k2.empty(), k3.empty()
        st.subheader("Incoming sources this minute")
        table_ph = st.empty()
        st.subheader("Alert log")
        log_ph = st.empty()
        st.subheader("Message to the security team (simulated)")
        msg_ph = st.empty()
    with left:
        graph_ph = st.empty()
    status_ph.info("Press Start. See the training choice in the sidebar.")
    c_reach.metric("Attack reached server", 0)
    c_stop.metric("Attack blocked", 0)
    c_coll.metric("Normal blocked", 0)
    if play:
        m0 = play[min(max(att[0] - s0, 0), len(play) - 1)] if att else play[0]
        fig = draw_server(m0, ed[ed["minute"] == m0], scores[scores["minute"] == m0], thr, dest, set())
        graph_ph.pyplot(fig)
        plt.close(fig)

    if st.button("Start replay", type="primary", key="sv_go"):
        blocked = set(st.session_state.get("blocklist", {})) if use_blocklist else set()
        alerted, log = set(), []
        alert_rows = []
        reached = stopped = collateral = alarms = 0
        siren_on = False
        first_alarm = None
        for m in play:
            e = ed[ed["minute"] == m]
            g = scores[scores["minute"] == m]
            risk = g.set_index("Source IP")["prob"].to_dict()
            stage = g.set_index("Source IP")["stage_pred"].to_dict()
            # traffic first (blocked sources are stopped), then the detector may block more
            for _, r in e.iterrows():
                if r["Source IP"] in blocked:
                    stopped += int(r["n_attack"])
                    collateral += int(r["n"] - r["n_attack"])
                else:
                    reached += int(r["n_attack"])
            live = [s for s in e["Source IP"].unique()
                    if risk.get(s, 0) >= thr and s not in blocked]
            fig = draw_server(m, e, g, thr, dest, blocked)
            graph_ph.pyplot(fig)
            plt.close(fig)
            if live:
                alarms += 1
                first_alarm = first_alarm or m
                top = max(live, key=lambda s: risk[s])
                status_ph.error(f"ALARM at {m:%H:%M}: {top} is attacking {dest} "
                                f"(looks like {stage.get(top, 'an attack')})"
                                f"\n\n**Why:** {explain(g[g['Source IP'] == top].iloc[0])}")
                if sound and not siren_on:
                    siren_on = True
                    audio_ph.audio(alarm_wav(int(time.time()) % 1000, siren_len),
                                   format="audio/wav", autoplay=True)
                for s in live:
                    if s not in alerted:
                        alerted.add(s)
                        notify(f"Alert on {dest}: {s} looks like {stage.get(s, 'an attack')}")
                        log.append(f"{m:%H:%M}  {s} flagged ({risk[s]:.0%}), "
                                   f"{'blocked' if auto else 'not blocked'}. "
                                   f"Why: {explain(g[g['Source IP'] == s].iloc[0])}")
                        rec = dict(time=f"{m:%H:%M}", source=s, server=dest,
                                   stage=stage.get(s, "an attack"), risk=f"{risk[s]:.0%}",
                                   action="blocked" if auto else "not blocked",
                                   why=explain(g[g["Source IP"] == s].iloc[0]))
                        alert_rows.append(rec)
                        if auto:
                            add_to_blocklist(rec)
                        if send_msg:
                            msg_ph.code(mock_email(rec), language=None)
                if auto:
                    blocked |= set(live)
            else:
                status_ph.success(f"{m:%H:%M}  Server traffic looks normal "
                                  f"(highest risk {g['prob'].max() if len(g) else 0:.0%})")
            t = e.groupby("Source IP").agg(n=("n", "sum"), na=("n_attack", "sum")).reset_index()
            t["Risk"] = t["Source IP"].map(risk).fillna(0.0)
            t["Status"] = np.where(t["Source IP"].isin(blocked) & ~t["Source IP"].isin(live), "Blocked",
                                   np.where(t["Risk"] >= thr, "ALARM", "Allowed"))
            t["Dataset label"] = np.where(t["na"] > 0, "attack", "normal")
            t = t.sort_values(["Risk", "n"], ascending=False).head(6)
            t["Risk"] = (t["Risk"] * 100).round(0).astype(int).astype(str) + "%"
            table_ph.dataframe(t[["Source IP", "n", "Risk", "Status", "Dataset label"]].rename(
                columns={"n": "Conversations"}), hide_index=True, width="stretch")
            log_ph.markdown("\n".join(f"- {x}" for x in log[-6:]) or "No alerts yet.")
            c_reach.metric("Attack reached server", reached)
            c_stop.metric("Attack blocked", stopped)
            c_coll.metric("Normal blocked", collateral)
            time.sleep(delay)
        st.session_state["report"] = dict(
            page="Protect a server", scenario=scenario, mode=mode, thr=thr, auto=auto,
            filters=f"at least {st.session_state.get('min_flows', 10)} conversations per minute, "
                    f"alarm after {st.session_state.get('streak_k', 1)} minute(s) in a row",
            minutes=len(play), alarms=alarms, reached=reached, stopped=stopped,
            collateral=collateral, alerts=alert_rows, made=pd.Timestamp.now())
        status_ph.info(f"Replay finished. The alarm rang in {alarms} of {len(play)} minutes.")
        st.subheader("Result of this replay")
        total = reached + stopped
        r1, r2, r3 = st.columns(3)
        r1.metric("Attack conversations blocked", "n/a" if total == 0 else f"{stopped / total:.0%}")
        r2.metric("Normal conversations wrongly blocked", collateral)
        if first_alarm is not None and first_attack is not None:
            r3.metric("Alarm vs attack start", f"{(first_alarm - first_attack).total_seconds() / 60:+.0f} min")
        else:
            r3.metric("Alarm vs attack start", "n/a")
        st.caption("The first minute of an attack always reaches the server, because the detector needs "
                   "to see it before it can raise the alarm. Blocking a source also blocks its normal "
                   "traffic, which is the 'wrongly blocked' number. This page detects and blocks an attack "
                   "that is happening now. It does not forecast one.")


LIVE_KINDS = {"Port scan": "Reconnaissance", "Flood (DoS)": "Impact",
              "Password guessing": "Initial Access"}


def make_live_scenario(agg, kind, rng, minutes=20, start=5, length=12):
    """Normal source-minutes plus one outside attacker whose minutes are copied
    from real recorded attack minutes of the chosen kind."""
    benign = agg[(agg["n_attack"] == 0) & (agg["n_flows"].between(1, 60))]
    pool = agg[(agg["top_stage"] == LIVE_KINDS[kind]) & (agg["n_attack"] >= ATTACK_MIN_FLOWS)]
    if benign.empty or pool.empty:
        return None
    t0 = pd.Timestamp("2026-01-01 09:00")
    normal_ips = ["192.168.10.12", "192.168.10.14", "192.168.10.15",
                  "192.168.10.17", "192.168.10.19", "192.168.10.25"]
    parts = []
    for i in range(minutes):
        m = t0 + pd.Timedelta(minutes=i)
        active = [ip for ip in normal_ips if rng.random() < 0.85]
        if active:
            nb = benign.sample(len(active), replace=True,
                               random_state=int(rng.integers(1_000_000_000))).copy()
            nb["Source IP"] = active
            nb["minute"] = m
            nb["n_attack"] = 0
            nb["top_stage"] = "Benign"
            parts.append(nb)
        if start <= i < start + length:
            ab = pool.sample(1, replace=True,
                             random_state=int(rng.integers(1_000_000_000))).copy()
            ab["Source IP"] = "203.0.113.77"
            ab["minute"] = m
            parts.append(ab)
    return pd.concat(parts, ignore_index=True), t0 + pd.Timedelta(minutes=start)


def apply_alarm_filter(s, thr, min_flows, k):
    """Same rule as filter_alarms, with the two settings passed in."""
    s = s.copy()
    s["prob_raw"] = s["prob"]
    hit = (s["prob_raw"] >= thr) & (s["n_flows"] >= min_flows)
    order = s.sort_values(["Source IP", "minute"]).index
    h = hit.loc[order]
    ip = s.loc[order, "Source IP"]
    mn = s.loc[order, "minute"]
    cont = (h & h.shift(fill_value=False) & (ip == ip.shift())
            & ((mn - mn.shift()) == pd.Timedelta(minutes=1)))
    run_id = (~cont).cumsum()
    streak = h.groupby(run_id).cumcount() + 1
    ok = (h & (streak >= k)).reindex(s.index).fillna(False)
    s["prob"] = np.where(ok, s["prob_raw"], np.minimum(s["prob_raw"], thr - 0.01))
    return s


def page_live():
    st.title("Live attack demo (simulated)")
    st.caption("A company server receives normal traffic from its own computers. Press the button "
               "and an outside attacker starts attacking it. The detector scores every source "
               "each minute, and the alarm, pop-up and blocking work as on the other pages.")
    if not need_data():
        return
    kind = st.sidebar.selectbox("Simulated attack", list(LIVE_KINDS), key="lv_kind")
    thr = st.sidebar.slider("Alarm threshold (risk)", 0.10, 0.95, 0.80, 0.05, key="lv_thr")
    delay = st.sidebar.slider("Seconds per minute of traffic", 0.05, 2.0, 0.7, 0.05, key="lv_dl")
    sound = st.sidebar.checkbox("Alarm sound", value=True, key="lv_snd")
    siren_len = st.sidebar.slider("Alarm length (seconds)", 5, 60, 50, 5, key="lv_siren")
    send_msg = st.sidebar.checkbox("Send alert message to security team (simulated)",
                                   value=True, key="lv_msg")
    use_blocklist = st.sidebar.checkbox(
        "Keep blocked sources blocked (use saved block list)", value=False, key="lv_bl",
        help="Sources blocked in earlier runs start this run already blocked. Turn this off "
             "to see the alarm ring again for the same attacker.")
    auto = st.sidebar.checkbox("Auto-block flagged sources", value=True, key="lv_auto")
    min_flows = st.sidebar.slider("Minimum conversations in a minute to alarm", 1, 200, 10, 1,
                                  key="lv_mf")
    k = st.sidebar.slider("Alarm after this many risky minutes in a row", 1, 5, 1, 1, key="lv_k")
    with st.spinner("First run only: summarising the traffic (about a minute)..."):
        agg = load_agg()
    with st.spinner("Training the detector..."):
        det, stg, const = train_models("None")
    dest = "192.168.10.50"

    left, right = st.columns([3, 2])
    with right:
        st.subheader(f"Server {dest}")
        status_ph = st.empty()
        audio_ph = st.empty()
        k1, k2, k3 = st.columns(3)
        c_reach, c_stop, c_coll = k1.empty(), k2.empty(), k3.empty()
        st.subheader("Alert log")
        log_ph = st.empty()
        st.subheader("Message to the security team (simulated)")
        msg_ph = st.empty()
    with left:
        graph_ph = st.empty()
    status_ph.info("Choose an attack type in the sidebar and press the button.")
    c_reach.metric("Attack reached server", 0)
    c_stop.metric("Attack blocked", 0)
    c_coll.metric("Normal blocked", 0)

    if st.button("Launch simulated attack", type="primary", key="lv_go"):
        rng = np.random.default_rng(int(time.time()))
        made = make_live_scenario(agg, kind, rng)
        if made is None:
            st.error("Not enough recorded examples of this attack type in the data.")
            return
        df, attack_start = made
        X = X_of(df)
        df["prob"] = det.predict_proba(X)[:, 1]
        df["stage_pred"] = stg.predict(X) if stg is not None else const
        df["is_attack"] = df["n_attack"] >= ATTACK_MIN_FLOWS
        df = apply_alarm_filter(df, thr, min_flows, k)
        edges = df[["minute", "Source IP"]].copy()
        edges["Destination IP"] = dest
        edges["n"] = df["n_flows"].astype(int)
        edges["n_attack"] = np.where(df["is_attack"], df["n_flows"], 0).astype(int)

        blocked = set(st.session_state.get("blocklist", {})) if use_blocklist else set()
        alerted, log = set(), []
        alert_rows = []
        reached = stopped = collateral = alarms = 0
        siren_on = False
        first_alarm = None
        minutes = sorted(df["minute"].unique())
        for m in minutes:
            e = edges[edges["minute"] == m]
            g = df[df["minute"] == m]
            risk = g.set_index("Source IP")["prob"].to_dict()
            stage = g.set_index("Source IP")["stage_pred"].to_dict()
            for _, r in e.iterrows():
                if r["Source IP"] in blocked:
                    stopped += int(r["n_attack"])
                    collateral += int(r["n"] - r["n_attack"])
                else:
                    reached += int(r["n_attack"])
            live = [s for s in e["Source IP"].unique()
                    if risk.get(s, 0) >= thr and s not in blocked]
            fig = draw_server(m, e, g, thr, dest, blocked)
            graph_ph.pyplot(fig)
            plt.close(fig)
            if live:
                alarms += 1
                first_alarm = first_alarm or m
                top = max(live, key=lambda s: risk[s])
                status_ph.error(f"ALARM at {m:%H:%M}: {top} is attacking {dest} "
                                f"(looks like {stage.get(top, 'an attack')})"
                                f"\n\n**Why:** {explain(g[g['Source IP'] == top].iloc[0])}")
                if sound and not siren_on:
                    siren_on = True
                    audio_ph.audio(alarm_wav(int(time.time()) % 1000, siren_len),
                                   format="audio/wav", autoplay=True)
                for s in live:
                    if s not in alerted:
                        alerted.add(s)
                        notify(f"Alert on {dest}: {s} looks like {stage.get(s, 'an attack')}")
                        log.append(f"{m:%H:%M}  {s} flagged ({risk[s]:.0%}), "
                                   f"{'blocked' if auto else 'not blocked'}. "
                                   f"Why: {explain(g[g['Source IP'] == s].iloc[0])}")
                        rec = dict(time=f"{m:%H:%M}", source=s, server=dest,
                                   stage=stage.get(s, "an attack"), risk=f"{risk[s]:.0%}",
                                   action="blocked" if auto else "not blocked",
                                   why=explain(g[g["Source IP"] == s].iloc[0]))
                        alert_rows.append(rec)
                        if auto:
                            add_to_blocklist(rec)
                        if send_msg:
                            msg_ph.code(mock_email(rec), language=None)
                if auto:
                    blocked |= set(live)
            else:
                status_ph.success(f"{m:%H:%M}  Server traffic looks normal")
            log_ph.markdown("\n".join(f"- {x}" for x in log[-6:]) or "No alerts yet.")
            c_reach.metric("Attack reached server", reached)
            c_stop.metric("Attack blocked", stopped)
            c_coll.metric("Normal blocked", collateral)
            time.sleep(delay)
        st.session_state["report"] = dict(
            page="Live attack demo", scenario=f"Simulated {kind}",
            mode="Demo (simulated attacker copied from recorded attack minutes)",
            thr=thr, auto=auto,
            filters=f"at least {min_flows} conversations per minute, "
                    f"alarm after {k} minute(s) in a row",
            minutes=len(minutes), alarms=alarms, reached=reached, stopped=stopped,
            collateral=collateral, alerts=alert_rows, made=pd.Timestamp.now())
        status_ph.info(f"Demo finished. The alarm rang in {alarms} of {len(minutes)} minutes.")
        st.subheader("Result of this demo")
        total = reached + stopped
        r1, r2, r3 = st.columns(3)
        r1.metric("Attack conversations blocked", "n/a" if total == 0 else f"{stopped / total:.0%}")
        r2.metric("Normal conversations wrongly blocked", collateral)
        if first_alarm is not None:
            r3.metric("Alarm after attack start", f"{(first_alarm - attack_start).total_seconds() / 60:+.0f} min")
        else:
            r3.metric("Alarm after attack start", "no alarm")
        st.caption("This is a simulation. The attacker's traffic pattern is copied from real recorded "
                   "attack minutes, and the detector has seen that kind of traffic in training. It "
                   "shows how the alarm, pop-up and blocking behave. It is not a test of how well "
                   "the detector finds new attacks. Blocking is simulated.")


def inject_style():
    st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [data-testid="stAppViewContainer"] { font-family: 'Inter','Segoe UI',system-ui,sans-serif; }
[data-testid="stAppViewContainer"] { background: linear-gradient(180deg,#f5f8fd 0%,#e9f0fa 100%); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.2rem; max-width: 1400px; }
#MainMenu, footer, [data-testid="stDeployButton"], .stDeployButton { display: none !important; }
h1 { color:#0b1b3a; font-weight:800 !important; letter-spacing:-0.5px; }
h2, h3 { color:#12305f; font-weight:700 !important; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li { color:#1f2a44; }
[data-testid="stMain"] [data-testid="stCaptionContainer"] { color:#5b6b86; }

[data-testid="stSidebar"], [data-testid="stSidebarContent"] { background: linear-gradient(180deg,#0b1b3a 0%,#123a73 100%); }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCheckbox"] p,
[data-testid="stSidebar"] [data-testid="stRadio"] label p { color:#e8eefc !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#9db6e6 !important; }
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"],
[data-testid="stSidebar"] [data-testid="stTickBarMin"],
[data-testid="stSidebar"] [data-testid="stTickBarMax"] { color:#bfe9ff !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.18); }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:6px 12px; border-radius:10px; width:100%; transition:background .15s; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(255,255,255,.10); }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background: rgba(34,211,238,.20); }
.brand { font-size:1.35rem; font-weight:800; color:#ffffff; line-height:1.25; padding:4px 0 10px 0; }
.brand span { font-size:.78rem; font-weight:600; color:#8fd3ff; letter-spacing:.6px; text-transform:uppercase; }

[data-testid="stMetric"] { background:#ffffff; border:1px solid #dbe5f3; border-left:5px solid #2563eb;
  border-radius:12px; padding:12px 16px; box-shadow:0 4px 14px rgba(15,40,90,.08); }
[data-testid="stMetricValue"] { color:#0b1b3a; font-weight:800; }
[data-testid="stMetricLabel"] p { color:#5b6b86; font-weight:600; }
[data-testid="stSidebar"] [data-testid="stMetric"] { background:rgba(255,255,255,.08); border-color:rgba(255,255,255,.2);
  border-left-color:#22d3ee; box-shadow:none; }
[data-testid="stSidebar"] [data-testid="stMetricValue"] { color:#ffffff; }
[data-testid="stSidebar"] [data-testid="stMetricLabel"] p { color:#bcd4ff !important; }

[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"] {
  background:linear-gradient(135deg,#ef4444,#b91c1c) !important; border:0 !important; color:#ffffff !important;
  font-weight:700; border-radius:10px; padding:.6rem 1.4rem; box-shadow:0 6px 16px rgba(185,28,28,.35);
  transition:transform .15s, box-shadow .15s; }
[data-testid="stBaseButton-primary"]:hover, .stButton > button[kind="primary"]:hover {
  transform:translateY(-2px); box-shadow:0 10px 22px rgba(185,28,28,.45); }
[data-testid="stBaseButton-secondary"] { border-radius:10px; font-weight:600; }

[data-testid="stAlert"] { border-radius:12px; box-shadow:0 4px 14px rgba(15,40,90,.08); }
@keyframes alarmPulse { 0% { box-shadow:0 0 0 0 rgba(239,68,68,.55); } 70% { box-shadow:0 0 0 14px rgba(239,68,68,0); }
  100% { box-shadow:0 0 0 0 rgba(239,68,68,0); } }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) { animation: alarmPulse 1.2s infinite; }

[data-testid="stImage"] img, [data-testid="stImageContainer"] img { background:#ffffff; border-radius:14px;
  border:1px solid #dbe5f3; box-shadow:0 6px 20px rgba(15,40,90,.10); }
[data-testid="stDataFrame"] { border-radius:12px; overflow:hidden; box-shadow:0 4px 14px rgba(15,40,90,.08); }
[data-testid="stExpander"] { border-radius:12px; background:#ffffff; }

.hero { display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap;
  background:linear-gradient(120deg,#0b1b3a 0%,#1d4ed8 55%,#06b6d4 100%); border-radius:16px;
  padding:18px 26px; margin-bottom:18px; box-shadow:0 10px 30px rgba(29,78,216,.28); }
.hero-tag { color:#9be7ff; font-size:.78rem; font-weight:700; letter-spacing:1.5px; text-transform:uppercase; }
.hero-title { color:#ffffff; font-size:1.7rem; font-weight:800; line-height:1.2; }
.hero-sub { color:#d6e4ff; font-size:.92rem; margin-top:2px; }
.hero-note { color:#bcd4ff; font-size:.75rem; margin-top:6px; }
.hero-pills span { display:inline-block; background:rgba(255,255,255,.16); color:#ffffff;
  border:1px solid rgba(255,255,255,.3); border-radius:999px; padding:5px 14px; margin:3px 4px;
  font-size:.85rem; font-weight:600; }
</style>""", unsafe_allow_html=True)


def show_banner():
    st.markdown("""<div class="hero"><div><div class="hero-tag">SIH26153 &middot; NTRO</div>
<div class="hero-title">Network Attack Alarm System</div>
<div class="hero-sub">Spot an attacking machine, explain why, block it, and report it.</div>
<div class="hero-note">Lab dataset CIC-IDS2017 &middot; blocking is simulated</div></div>
<div class="hero-pills"><span>&#128269; Detect</span><span>&#128161; Explain</span><span>&#128721; Block</span><span>&#128196; Report</span></div></div>""",
                unsafe_allow_html=True)


# ------------------------------------------------------------------ main
st.set_page_config(page_title="SIH26153: Network attack alarm", page_icon="🛡", layout="wide")
inject_style()
PAGES = {"Home": page_home, "Live alarm replay": page_replay,
         "Protect a server": page_server, "Live attack demo": page_live, "Blocked sources": page_blocklist,
         "Report": page_report, "Upload and analyse": page_upload, "Forecasting results": page_forecast,
         "Limits": page_limits}
st.sidebar.markdown("<div class='brand'>&#128737; SIH26153<br><span>Network Attack Alarm</span></div>",
                    unsafe_allow_html=True)
choice = st.sidebar.radio("Page", list(PAGES), key="page")
st.sidebar.divider()
show_banner()
PAGES[choice]()
