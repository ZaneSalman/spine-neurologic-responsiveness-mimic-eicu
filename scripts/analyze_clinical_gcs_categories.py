from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".python_deps"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint


RNG = np.random.default_rng(20260804)
N_BOOT = 2000


def binary_outcome(series):
    return series.astype(str).str.lower().map({"1": 1, "0": 0, "true": 1, "false": 0})


def wilson(events, total):
    low, high = proportion_confint(events, total, alpha=0.05, method="wilson")
    return float(low), float(high)


def summarize_groups(frame, group_col, order, database_label):
    rows = []
    for group in order:
        part = frame[frame[group_col] == group]
        n = len(part)
        events = int(part.late_abd.sum())
        low, high = wilson(events, n)
        rows.append({
            "analysis": database_label,
            "group": group,
            "n": n,
            "events": events,
            "event_rate": events / n,
            "event_rate_ci_low": low,
            "event_rate_ci_high": high,
        })
    return rows


def metric_values(y, positive):
    y = np.asarray(y, dtype=int)
    positive = np.asarray(positive, dtype=bool)
    tp = int(np.sum(positive & (y == 1)))
    tn = int(np.sum(~positive & (y == 0)))
    fp = int(np.sum(positive & (y == 0)))
    fn = int(np.sum(~positive & (y == 1)))
    return {
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "ppv": tp / (tp + fp),
        "npv": tn / (tn + fn),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def diagnostic_summary(frame, threshold):
    y = frame.late_abd.to_numpy(int)
    gcs = frame.gcs_first.to_numpy(float)
    observed = metric_values(y, gcs <= threshold)
    samples = {name: [] for name in ["sensitivity", "specificity", "ppv", "npv"]}
    for _ in range(N_BOOT):
        idx = RNG.integers(0, len(frame), len(frame))
        if len(np.unique(y[idx])) < 2:
            continue
        result = metric_values(y[idx], gcs[idx] <= threshold)
        for name in samples:
            samples[name].append(result[name])
    row = {"rule": f"GCS ≤{threshold}", "n": len(frame), "events": int(y.sum()), **observed}
    for name, values in samples.items():
        row[f"{name}_ci_low"], row[f"{name}_ci_high"] = np.percentile(values, [2.5, 97.5])
    return row


# First valid GCS categories in the harmonized MIMIC-IV/eICU incident-risk cohort.
combined = pd.read_csv(ROOT / "two_database_harmonized_cohort.csv")
combined["late_abd"] = binary_outcome(combined.late_abd)
combined = combined.dropna(subset=["gcs_first", "late_abd"]).copy()
combined["gcs_category"] = pd.cut(
    combined.gcs_first,
    bins=[2, 12, 14, 15],
    labels=["GCS ≤12", "GCS 13–14", "GCS 15"],
)
category_order = ["GCS ≤12", "GCS 13–14", "GCS 15"]
category_rows = summarize_groups(combined, "gcs_category", category_order, "Pooled")
for database in ["MIMIC-IV", "eICU"]:
    category_rows += summarize_groups(
        combined[combined.database == database], "gcs_category", category_order, database
    )
category_results = pd.DataFrame(category_rows)

diagnostic_results = pd.DataFrame([
    diagnostic_summary(combined, 14),
    diagnostic_summary(combined, 12),
])

# First-to-last 24-hour GCS change in MIMIC-IV. A two-point margin limits
# reclassification from single-point measurement variation.
events = pd.read_csv(ROOT / "value_level_chartevents_7d.csv.gz")
risk = pd.read_csv(ROOT / "analytic_cohort_dynamic_trajectories.csv")[[
    "subject_id", "stay_id", "late_abd", "age", "male", "sedative_any_24h"
]]
procedure = pd.read_csv(ROOT / "analytic_cohort_procedure_enhanced.csv")[[
    "subject_id", "stay_id", "invasive_vent_any_24h"
]]
risk = risk.merge(procedure, on=["subject_id", "stay_id"], how="left", validate="one_to_one")
gcs = events[(events.domain == "gcs") & events.hours_from_icu.between(0, 24, inclusive="left")].copy()
wide = gcs.pivot_table(
    index=["subject_id", "stay_id", "charttime", "hours_from_icu"],
    columns="label", values="valuenum", aggfunc="last",
).reset_index()
components = [column for column in wide.columns if str(column).startswith("GCS -")]
wide["gcs_total"] = wide[components].sum(axis=1, min_count=3)
wide = wide[wide.gcs_total.between(3, 15)].sort_values([
    "subject_id", "stay_id", "hours_from_icu"
])
trajectory = wide.groupby(["subject_id", "stay_id"]).agg(
    first_gcs=("gcs_total", "first"),
    last_gcs=("gcs_total", "last"),
    first_gcs_time=("hours_from_icu", "first"),
    last_gcs_time=("hours_from_icu", "last"),
    gcs_measurements=("gcs_total", "size"),
).reset_index()
trajectory["observation_span_hours"] = trajectory.last_gcs_time - trajectory.first_gcs_time
trajectory["gcs_change"] = trajectory.last_gcs - trajectory.first_gcs
trajectory["trajectory_group"] = np.select(
    [trajectory.gcs_change <= -2, trajectory.gcs_change >= 2],
    ["Declining", "Improving"], default="Stable",
)
trajectory = trajectory.merge(risk, on=["subject_id", "stay_id"], how="inner", validate="one_to_one")
trajectory_order = ["Declining", "Stable", "Improving"]
trajectory_results = pd.DataFrame(summarize_groups(
    trajectory, "trajectory_group", trajectory_order, "MIMIC-IV"
))

# Post hoc stability analyses for the clinically interpretable >=2-point decline.
# These analyses test whether the signal persists when trajectories span a
# meaningful interval and when early sedation or ventilation is absent.
trajectory["decline_ge2"] = (trajectory.gcs_change <= -2).astype(int)
trajectory["sedative_any_24h"] = trajectory.sedative_any_24h.fillna(0).astype(int)
trajectory["invasive_vent_any_24h"] = trajectory.invasive_vent_any_24h.fillna(0).astype(int)
restrictions = {
    "All trajectories": pd.Series(True, index=trajectory.index),
    "Observation span >=6 h": trajectory.observation_span_hours >= 6,
    "No early sedative": trajectory.sedative_any_24h == 0,
    "No early invasive ventilation": trajectory.invasive_vent_any_24h == 0,
    "Span >=6 h; no sedative or ventilation": (
        (trajectory.observation_span_hours >= 6)
        & (trajectory.sedative_any_24h == 0)
        & (trajectory.invasive_vent_any_24h == 0)
    ),
}
robustness_rows = []
for analysis, mask in restrictions.items():
    part = trajectory.loc[mask].copy()
    for label, decline_value in [("No >=2-point decline", 0), (">=2-point decline", 1)]:
        group = part[part.decline_ge2 == decline_value]
        n = len(group)
        events_n = int(group.late_abd.sum())
        low, high = wilson(events_n, n) if n else (np.nan, np.nan)
        robustness_rows.append({
            "analysis": analysis, "group": label, "n": n, "events": events_n,
            "event_rate": events_n / n if n else np.nan,
            "event_rate_ci_low": low, "event_rate_ci_high": high,
        })
robustness_results = pd.DataFrame(robustness_rows)

model_frame = trajectory.dropna(subset=["late_abd", "first_gcs", "age", "male"]).copy()
model_frame["age_per_10y"] = (model_frame.age - model_frame.age.mean()) / 10
model_frame["first_gcs_per_point"] = model_frame.first_gcs - model_frame.first_gcs.mean()
X = sm.add_constant(model_frame[["decline_ge2", "first_gcs_per_point", "age_per_10y", "male"]].astype(float))
fit = sm.Logit(model_frame.late_abd.astype(int), X).fit(disp=False)
ci = fit.conf_int()
adjusted_results = pd.DataFrame({
    "term": fit.params.index,
    "odds_ratio": np.exp(fit.params.values),
    "ci_low": np.exp(ci[0].values),
    "ci_high": np.exp(ci[1].values),
    "p_value": fit.pvalues.values,
    "n": len(model_frame),
    "events": int(model_frame.late_abd.sum()),
})

category_results.to_csv(ROOT / "gcs_category_event_rates.csv", index=False)
diagnostic_results.to_csv(ROOT / "gcs_threshold_diagnostic_performance.csv", index=False)
trajectory_results.to_csv(ROOT / "gcs_trajectory_event_rates.csv", index=False)
trajectory.to_csv(ROOT / "gcs_trajectory_patient_level.csv", index=False)
robustness_results.to_csv(ROOT / "gcs_decline_robustness.csv", index=False)
adjusted_results.to_csv(ROOT / "gcs_decline_adjusted_model.csv", index=False)

# Clinical figure contract: absolute-risk gradient plus a simple deterioration
# trigger. The banner states the intended use and guards against diagnostic
# overinterpretation.
fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.8))
ink, grid = "#222831", "#E5E7EB"
blue, blue_light, orange = "#2F6F9F", "#8FB4CF", "#D4873B"

pooled_order = ["GCS 15", "GCS 13–14", "GCS ≤12"]
pooled = category_results[category_results.analysis == "Pooled"].set_index("group").loc[pooled_order]
y = np.arange(len(pooled))
rates = pooled.event_rate.to_numpy() * 100
xerr = np.vstack([
    (pooled.event_rate - pooled.event_rate_ci_low).to_numpy() * 100,
    (pooled.event_rate_ci_high - pooled.event_rate).to_numpy() * 100,
])
axes[0].barh(y, rates, color=[blue_light, blue, orange], height=0.58, edgecolor=ink, linewidth=0.7)
axes[0].errorbar(rates, y, xerr=xerr, fmt="none", ecolor=ink, capsize=4, lw=1.2)
axes[0].set_yticks(y, pooled_order)
axes[0].invert_yaxis()
axes[0].set_title("A  Lower early GCS, higher observed risk", loc="left", fontsize=10.8, fontweight="bold", pad=10)
for yi, row in enumerate(pooled.itertuples()):
    axes[0].text(row.event_rate * 100 + 2.2, yi - 0.20,
                 f"{row.event_rate*100:.1f}%  ({row.events}/{row.n})",
                 va="center", fontsize=9.3, color=ink)

decline = trajectory[trajectory.trajectory_group == "Declining"]
no_decline = trajectory[trajectory.trajectory_group != "Declining"]
change_rows = []
for label, frame in [("No ≥2-point decline", no_decline), ("≥2-point decline", decline)]:
    n, events_n = len(frame), int(frame.late_abd.sum())
    low, high = wilson(events_n, n)
    change_rows.append((label, n, events_n, events_n / n, low, high))
change = pd.DataFrame(change_rows, columns=["group", "n", "events", "rate", "low", "high"])
y2 = np.arange(len(change))
rates2 = change.rate.to_numpy() * 100
xerr2 = np.vstack([(change.rate-change.low).to_numpy()*100, (change.high-change.rate).to_numpy()*100])
axes[1].barh(y2, rates2, color=[blue_light, orange], height=0.58, edgecolor=ink, linewidth=0.7)
axes[1].errorbar(rates2, y2, xerr=xerr2, fmt="none", ecolor=ink, capsize=4, lw=1.2)
axes[1].set_yticks(y2, change.group)
axes[1].invert_yaxis()
axes[1].set_title("B  Early deterioration as a reassessment signal", loc="left", fontsize=10.8, fontweight="bold", pad=10)
for yi, row in enumerate(change.itertuples()):
    axes[1].text(row.rate * 100 + 2.2, yi - 0.20,
                 f"{row.rate*100:.1f}%  ({row.events}/{row.n})",
                 va="center", fontsize=9.3, color=ink)

for ax in axes:
    ax.set_xlabel("Subsequent acute brain dysfunction (%)")
    ax.set_xlim(0, 100)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)

fig.suptitle("Low or declining early GCS marks higher observed risk", fontsize=15, fontweight="bold", x=0.04, y=0.975, ha="left", color=ink)
fig.text(0.04, 0.905, "Incident delirium or RASS-defined coma during hours 24–168; exposure measured during ICU hours 0–24",
         fontsize=9.5, color="#4B5563")
fig.text(0.04, 0.095,
         "Clinical interpretation  •  A decline should prompt reassessment of sedation, ventilation, metabolic factors, and neurologic or surgical causes.",
         fontsize=9.2, fontweight="bold", color=ink,
         bbox={"boxstyle": "round,pad=0.55", "facecolor": "#F3F6F8", "edgecolor": "#C9D2D9"})
fig.text(0.04, 0.025,
         "Observed proportions with Wilson 95% confidence intervals. The declining subgroup included 12 patients. Monitoring signal—not a diagnostic rule.",
         fontsize=8.4, color="#4B5563")
fig.subplots_adjust(left=0.11, right=0.98, bottom=0.25, top=0.78, wspace=0.60)
fig.savefig(ROOT / "figures" / "Figure_6_Clinical_GCS_Risk_Groups.png", dpi=300, bbox_inches="tight")
fig.savefig(ROOT / "figures" / "Figure_6_Clinical_GCS_Risk_Groups.svg", bbox_inches="tight")
plt.close(fig)

summary = {
    "pooled_complete_n": int(len(combined)),
    "pooled_events": int(combined.late_abd.sum()),
    "trajectory_n": int(len(trajectory)),
    "trajectory_events": int(trajectory.late_abd.sum()),
    "trajectory_definition": "Declining: last minus first GCS <= -2; stable: -1 to +1; improving: >= +2 during ICU hours 0-24.",
    "decline_analysis_status": "Post hoc exploratory clinical-interpretability analysis.",
}
(ROOT / "gcs_clinical_analysis_summary.json").write_text(json.dumps(summary, indent=2))
print(category_results.to_string(index=False))
print(diagnostic_results.to_string(index=False))
print(trajectory_results.to_string(index=False))
print(robustness_results.to_string(index=False))
print(adjusted_results.to_string(index=False))
