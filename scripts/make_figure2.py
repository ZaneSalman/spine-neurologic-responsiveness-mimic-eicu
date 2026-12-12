"""Figure 2 of the manuscript, drawn from the aggregate results.

Usage: python make_figure2.py first_gcs_manuscript_results.json
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

r = json.load(open(sys.argv[1]))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(2, 1, figsize=(6.5, 5.4), gridspec_kw={"height_ratios": [1.05, 1]})
for lab, off, marker, colour, face, name in [("15", -0.11, "o", "#1f5f99", "#1f5f99", "First GCS 15"),
                                            ("below15", 0.11, "s", "#c45a00", "white", "First GCS below 15")]:
    for i, group in enumerate(["unsedated", "sedated"]):
        s = r[f"strata|{group}|{lab}"]
        a.errorbar(i + off, s["pct"], yerr=[[s["pct"] - s["low"]], [s["high"] - s["pct"]]], fmt=marker, ms=6, mfc=face,
                   mec=colour, ecolor=colour, capsize=3, lw=1.2, label=name if i == 0 else None)
        a.text(i + off + (-0.05 if off < 0 else 0.05), s["pct"], f"{s['events']}/{s['n']}", va="center",
               ha="right" if off < 0 else "left", color="#333")
a.set_xticks([0, 1], ["No early sedative", "Early sedative"])
a.set_xlim(-0.5, 1.5)
a.set_ylim(0, 60)
a.set_ylabel("Later delirium or coma (%)")
a.legend(frameon=False, loc="upper left")
rows = [("All patients", "restriction|all|late_abd|gcs_first"), ("Adjusted for sedative", "sedative_adjusted"),
        ("No early ventilation", "restriction|no_vent|late_abd|gcs_first"),
        ("No early sedative", "restriction|no_sed|late_abd|gcs_first"),
        ("Neither", "restriction|neither|late_abd|gcs_first"),
        ("Sedated patients only", "restriction|sedated_only|late_abd|gcs_first")]
labels = []
for i, (label, key) in enumerate(rows):
    s, y = r[key], len(rows) - 1 - i
    b.errorbar(s["or"], y, xerr=[[s["or"] - s["low"]], [s["high"] - s["or"]]], fmt="o", color="#1f5f99",
               capsize=3, ms=5, lw=1.2)
    b.text(1.62, y, f"{s['or']:.2f} ({s['low']:.2f}–{s['high']:.2f})", va="center")
    labels.append(f"{label} ({s['events']}/{s['n']})")
b.axvline(1, color="#555", ls="--", lw=0.9)
b.set_xscale("log")
b.set_xlim(0.4, 2.4)
b.set_xticks([0.5, 0.75, 1, 1.5], ["0.5", "0.75", "1", "1.5"])
b.xaxis.set_minor_formatter(NullFormatter())
b.tick_params(axis="x", which="minor", length=0)
b.set_yticks(range(len(rows)), labels[::-1])
b.set_xlabel("Odds ratio per SD higher first GCS")
fig.tight_layout(h_pad=2)
for ax, letter in [(a, "a"), (b, "b")]:
    fig.text(0.01, ax.get_position().y1 + 0.01, letter, fontweight="bold", fontsize=11)
fig.savefig("Figure_2.png", dpi=400, bbox_inches="tight")
