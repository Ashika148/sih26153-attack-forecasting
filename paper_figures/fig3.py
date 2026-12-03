import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "font.family": "serif"})

rows = [
    ["Reconnaissance", "PortScan", "158,804"],
    ["Initial Access",
     "FTP-Patator, SSH-Patator, Infiltration, Heartbleed,\nWeb Attack (Brute Force, XSS, SQL Injection)",
     "16,059"],
    ["Command and Control", "Bot", "1,956"],
    ["Impact",
     "DoS Hulk, DoS GoldenEye, DoS slowloris,\nDoS Slowhttptest, DDoS",
     "379,737"],
    ["Benign (no attack)", "BENIGN", "2,271,320"],
]

fig, ax = plt.subplots(figsize=(7.0, 2.4))
ax.axis("off")

tbl = ax.table(cellText=rows,
               colLabels=["ATT&CK stage", "Dataset labels mapped", "Flows (cleaned)"],
               colWidths=[0.22, 0.58, 0.20],
               loc="center", cellLoc="left")
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)

for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("0.5")
    cell.set_linewidth(0.5)
    if r == 0:
        cell.set_facecolor("0.85")
        cell.set_text_props(weight="bold")
        cell.set_height(0.11)
    else:
        lines = rows[r - 1][1].count("\n") + 1
        cell.set_height(0.07 * lines + 0.05)

fig.savefig("paper_figures/fig3_mapping.pdf", bbox_inches="tight")
fig.savefig("paper_figures/fig3_mapping.png", dpi=300, bbox_inches="tight")
print("saved")