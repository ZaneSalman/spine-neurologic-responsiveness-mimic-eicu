from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".python_deps"))

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = ROOT / "figures" / "Supplementary_Figure_S3_Proposed_Surveillance_Workflow.png"
OUT_SVG = OUT.with_suffix(".svg")

fig, ax = plt.subplots(figsize=(12, 5.5))
ax.set_xlim(0, 12)
ax.set_ylim(0, 5)
ax.axis("off")

ink = "#24313A"
blue = "#DDEBF5"
orange = "#FCE7D2"
green = "#E1F0E5"
gray = "#F2F4F5"
edge = "#6B7780"


def box(x, y, w, h, title, detail, color):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        linewidth=1.2, edgecolor=edge, facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
            fontsize=11, fontweight="bold", color=ink)
    ax.text(x + w / 2, y + h * 0.32, detail, ha="center", va="center",
            fontsize=7.7, color=ink, linespacing=1.25)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15,
        linewidth=1.3, color=edge,
    ))


box(0.35, 1.85, 2.0, 1.65, "Observe", "Routine serial GCS\nand structured\ndelirium/RASS assessment", blue)
box(2.85, 1.85, 2.0, 1.65, "Recognize", "Low GCS or a\nnew decline in\nresponsiveness", orange)
box(5.35, 1.85, 2.0, 1.65, "Reassess", "Repeat examination;\nreview sedation, airway,\nventilation, and oxygenation", gray)
box(7.85, 1.85, 2.0, 1.65, "Investigate", "Check metabolic, infectious,\nneurologic, and\nsurgical causes", gray)
box(10.35, 1.85, 1.3, 1.65, "Escalate", "Communicate\nand intensify\nsurveillance", green)

for x1, x2 in [(2.35, 2.85), (4.85, 5.35), (7.35, 7.85), (9.85, 10.35)]:
    arrow(x1, 2.68, x2, 2.68)

ax.text(0.35, 4.45, "Proposed response to worsening early neurologic responsiveness after spine surgery",
        fontsize=15, fontweight="bold", color=ink, ha="left")
ax.text(0.35, 4.03, "A clinical interpretation of the observational findings—not a validated protocol or treatment algorithm",
        fontsize=10.2, color="#52616B", ha="left")
ax.text(0.35, 0.72,
        "The pathway emphasizes reassessment of reversible contributors before attributing impaired responsiveness to delirium or neurologic injury.",
        fontsize=9.6, color=ink, ha="left")
ax.text(0.35, 0.30,
        "GCS = Glasgow Coma Scale; RASS = Richmond Agitation-Sedation Scale.",
        fontsize=8.8, color="#52616B", ha="left")

fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(OUT_SVG, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(OUT)
