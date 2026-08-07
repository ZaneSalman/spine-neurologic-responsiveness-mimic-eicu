from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".python_deps"))

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

INK = "#20242A"
BLUE = "#2C6E9E"
BLUE_LIGHT = "#DDEBF4"
ORANGE = "#C7772D"
GOLD_LIGHT = "#F6E7C9"
GREY = "#707982"
LIGHT_GREY = "#E7EAED"

mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=450, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# Figure 1: cohort flow.
fig, ax = plt.subplots(figsize=(7.0, 6.1))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

boxes = [
    (0.18, 0.83, 0.64, 0.11, "Derived spine-surgery-labeled ICU cohort", "464 unique patients"),
    (0.18, 0.63, 0.64, 0.11, "Acute brain dysfunction during hours 0–24", "177 excluded from the incident-risk cohort"),
    (0.18, 0.43, 0.64, 0.11, "Incident-risk cohort", "287 patients without early delirium or RASS-defined coma"),
]
for x, y, w, h, title, subtitle in boxes:
    face = BLUE_LIGHT if y != 0.63 else GOLD_LIGHT
    edge = BLUE if y != 0.63 else ORANGE
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
                                facecolor=face, edgecolor=edge, linewidth=1.5))
    ax.text(x + w/2, y + h*0.64, title, ha="center", va="center", weight="bold", fontsize=11)
    ax.text(x + w/2, y + h*0.30, subtitle, ha="center", va="center", fontsize=9.5)
for y1, y2 in [(0.83, 0.74), (0.63, 0.54)]:
    ax.add_patch(FancyArrowPatch((0.5, y1), (0.5, y2), arrowstyle="-|>", mutation_scale=13,
                                 linewidth=1.3, color=GREY))

outcomes = [
    (0.08, 0.15, 0.38, 0.14, "No incident event", "229 patients (79.8%)", LIGHT_GREY, GREY),
    (0.54, 0.15, 0.38, 0.14, "Incident acute brain dysfunction", "58 patients (20.2%) during hours 24–168", BLUE_LIGHT, BLUE),
]
for x, y, w, h, title, subtitle, face, edge in outcomes:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
                                facecolor=face, edgecolor=edge, linewidth=1.5))
    title_size = 9.1 if "Incident acute" in title else 10.5
    subtitle_size = 8.5 if "hours 24" in subtitle else 9.2
    ax.text(x + w/2, y + h*0.63, title, ha="center", va="center", weight="bold", fontsize=title_size)
    ax.text(x + w/2, y + h*0.29, subtitle, ha="center", va="center", fontsize=subtitle_size)
ax.plot([0.5, 0.5], [0.43, 0.35], color=GREY, lw=1.3)
ax.plot([0.27, 0.73], [0.35, 0.35], color=GREY, lw=1.3)
for x in [0.27, 0.73]:
    ax.add_patch(FancyArrowPatch((x, 0.35), (x, 0.29), arrowstyle="-|>", mutation_scale=13,
                                 linewidth=1.3, color=GREY))
ax.set_title("Cohort construction and temporally separated outcome", loc="left", pad=12, weight="bold")
ax.text(0, 0.985, "MIMIC-IV derived spine-surgery category; one index admission per patient",
        transform=ax.transAxes, ha="left", va="top", fontsize=9.5, color=GREY)
save(fig, "Figure_1_Cohort_Flow")


# Figure 2: key adjusted association estimates.
adj = pd.read_csv(ROOT / "adjusted_model_results.csv")
opioid = pd.read_csv(ROOT / "opioid_adjusted_model_results.csv")
sens = pd.read_csv(ROOT / "sensitivity_model_results.csv")

rows = []
def take(frame, model, term, label, group):
    r = frame[(frame.model == model) & (frame.term == term)].iloc[0]
    rows.append({"label": label, "group": group, "or": r["or"], "low": r.ci_low, "high": r.ci_high})

take(adj, "primary_mean_incident_abd", "pain_mean_z", "Mean pain, per SD", "Primary")
take(adj, "primary_mean_incident_abd", "mh_any", "Mental-health/substance-use composite", "Primary")
take(adj, "variability_incident_abd", "pain_sd_z", "Pain variability, per SD", "Sensitivity")
take(sens, "high_max_pain_incident_abd", "high_max_pain", "Maximum pain ≥8", "Sensitivity")
take(opioid, "pain_mme_joint", "log_mme_z", "Log-MME, per SD", "Opioid")
take(opioid, "pain_admin_count_joint", "opioid_admin_n_z", "Opioid administration count, per SD", "Opioid")
take(opioid, "pain_any_opioid_joint", "any_opioid", "Any opioid administration", "Opioid")
take(opioid, "residual_pain_opioid_discordance", "discordance_residual", "Pain–opioid discordance, per SD", "Discordance")
forest = pd.DataFrame(rows)

fig, ax = plt.subplots(figsize=(7.2, 5.7))
y = np.arange(len(forest))[::-1]
colors = [BLUE if g in ("Primary", "Discordance") else ORANGE if g == "Opioid" else GREY for g in forest.group]
markers = ["o" if g == "Primary" else "s" if g == "Opioid" else "D" if g == "Discordance" else "^" for g in forest.group]
for yi, (_, r), c, m in zip(y, forest.iterrows(), colors, markers):
    ax.errorbar(r["or"], yi, xerr=[[r["or"]-r.low], [r.high-r["or"]]], fmt=m, ms=6.5,
                color=c, markerfacecolor="white", markeredgewidth=1.5, capsize=3, lw=1.4)
    ax.text(5.6, yi, f"{r['or']:.2f} ({r.low:.2f}–{r.high:.2f})", va="center", ha="left", fontsize=9.2)
ax.axvline(1, color=INK, lw=1.0, ls="--")
ax.set_xscale("log")
ax.set_xlim(0.22, 10)
ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], labels=["0.25", "0.5", "1", "2", "4", "8"])
ax.set_yticks(y, forest.label)
ax.set_xlabel("Adjusted odds ratio (log scale)")
ax.grid(axis="x", color=LIGHT_GREY, lw=0.8)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0, pad=8)
ax.set_title("Adjusted associations with incident acute brain dysfunction", loc="left", weight="bold", pad=22)
ax.text(0, 1.01, "Point estimates and 95% confidence intervals; vertical line indicates no association",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=9.3, color=GREY)
fig.subplots_adjust(left=0.39, right=0.82, top=0.84, bottom=0.12)
save(fig, "Figure_2_Adjusted_Associations")


# Figure 3: prediction discrimination and calibration from out-of-fold probabilities.
results = json.loads((ROOT / "trajectory_model_results.json").read_text())
pred = pd.read_csv(ROOT / "trajectory_model_predictions.csv")
model_keys = ["baseline", "static_pain_opioid", "dynamic_trajectory"]
model_labels = ["Baseline clinical", "+ Static pain/MME", "+ Dynamic trajectories"]
model_colors = [GREY, ORANGE, BLUE]
model_markers = ["o", "s", "D"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 4.45), gridspec_kw={"width_ratios": [1.05, 1.0]})
yy = np.arange(3)[::-1]
for yi, key, label, color, marker in zip(yy, model_keys, model_labels, model_colors, model_markers):
    auc = results[key]["repeated_5fold_cv"]["auroc"]
    low, high = results[key]["patient_bootstrap_interval"]["auroc"]
    ax1.errorbar(auc, yi, xerr=[[auc-low], [high-auc]], fmt=marker, color=color,
                 markerfacecolor="white", markeredgewidth=1.5, ms=7, capsize=3, lw=1.5)
ax1.set_yticks(yy, model_labels)
ax1.set_xlim(0.58, 0.86)
ax1.set_xticks([0.6, 0.7, 0.8])
ax1.grid(axis="x", color=LIGHT_GREY, lw=0.8)
ax1.spines[["top", "right", "left"]].set_visible(False)
ax1.tick_params(axis="y", length=0, pad=7)
ax1.set_xlabel("Cross-validated AUROC")
ax1.set_title("A  Discrimination", loc="left", weight="bold")

def calibration_points(y, p, bins=5):
    frame = pd.DataFrame({"y": y, "p": p})
    frame["bin"] = pd.qcut(frame.p.rank(method="first"), bins, labels=False)
    return frame.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()

for key, label, color, marker in zip(model_keys, model_labels, model_colors, model_markers):
    points = calibration_points(pred.late_abd, pred[f"{key}_probability"])
    ax2.plot(points.predicted, points.observed, marker=marker, ms=5.5, lw=1.4, color=color,
             markerfacecolor="white", markeredgewidth=1.2, label=label)
ax2.plot([0, 0.5], [0, 0.5], color=INK, ls="--", lw=1.0, label="Ideal")
ax2.set_xlim(0, 0.5); ax2.set_ylim(0, 0.5)
ax2.set_aspect("equal", adjustable="box")
ax2.set_xlabel("Mean predicted probability")
ax2.set_ylabel("Observed event proportion")
ax2.grid(color=LIGHT_GREY, lw=0.8)
ax2.spines[["top", "right"]].set_visible(False)
ax2.set_title("B  Calibration", loc="left", weight="bold")
ax2.legend(frameon=False, fontsize=7.4, loc="upper left", ncol=1,
           handlelength=2.2, borderaxespad=0.45, labelspacing=0.3)
fig.suptitle("Internal validation of prediction models", x=0.075, y=0.99, ha="left", weight="bold", fontsize=12)
fig.text(0.075, 0.925, "Repeated five-fold cross-validation; 287 patients and 58 events",
         ha="left", va="top", fontsize=9.2, color=GREY)
fig.subplots_adjust(left=0.22, right=0.985, top=0.74, bottom=0.15, wspace=0.38)
save(fig, "Figure_3_Prediction_Performance")

chart_map = pd.DataFrame([
    {"figure": 1, "question": "How was the incident-risk cohort formed?", "form": "cohort flow diagram", "takeaway": "287 patients remained at risk; 58 later events occurred", "palette": "blue/orange/neutrals"},
    {"figure": 2, "question": "How precise were the key adjusted associations?", "form": "forest plot", "takeaway": "Most estimates were imprecise and crossed the null", "palette": "blue/orange/neutrals"},
    {"figure": 3, "question": "Did dynamic trajectories improve prediction?", "form": "interval plot plus calibration plot", "takeaway": "Dynamic trajectories modestly improved performance but uncertainty remained", "palette": "blue/orange/neutrals"},
])
chart_map.to_csv(OUT / "figure_chart_map.csv", index=False)
print("Created figures in", OUT)
