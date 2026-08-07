from pathlib import Path
import json
import sys
import warnings

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".python_deps"))

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy.stats import chi2
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 20260802
RNG = np.random.default_rng(SEED)
N_BOOT = 1000

INK = "#20242A"
BLUE = "#2C6E9E"
ORANGE = "#C7772D"
GREY = "#707982"
LIGHT_GREY = "#E7EAED"
mpl.rcParams.update({
    "font.family": "Arial", "font.size": 9.5, "axes.titlesize": 11,
    "axes.labelsize": 9.5, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
})


baseline = ["age", "male", "elixhauser_score", "gcs_admission", "other_neurological", "direct_icu_admission", "mh_any"]
static = baseline + ["pain_mean", "log_mme"]
full_dynamic = static + ["pain_slope_12h", "log_mme_change_12h", "sedative_event_n_24h", "rass_slope_12h", "gcs_slope_12h"]


def pipeline(columns):
    preparation = ColumnTransformer([("numeric", Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ]), columns)])
    return Pipeline([
        ("prepare", preparation),
        ("model", LogisticRegression(C=0.1, penalty="l2", solver="liblinear", max_iter=2000)),
    ])


def performance(y, p):
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


cohort = pd.read_csv(ROOT / "analytic_cohort_dynamic_trajectories.csv")
cohort["year_start"] = cohort.anchor_year_group.str.extract(r"(\d{4})")[0].astype(int)
development = cohort[cohort.year_start <= 2014].copy()
temporal_test = cohort[cohort.year_start >= 2017].copy()

temporal_results = {}
for name, columns in [("baseline", baseline), ("static_pain_opioid", static), ("full_dynamic", full_dynamic)]:
    model = pipeline(columns)
    model.fit(development[columns], development.late_abd.astype(int))
    y = temporal_test.late_abd.astype(int).to_numpy()
    p = model.predict_proba(temporal_test[columns])[:, 1]
    point = performance(y, p)
    boot = {k: [] for k in point}
    for _ in range(N_BOOT):
        idx = RNG.integers(0, len(y), len(y))
        if np.unique(y[idx]).size < 2:
            continue
        values = performance(y[idx], p[idx])
        for key in boot:
            boot[key].append(values[key])
    temporal_results[name] = {
        "development_n": int(len(development)), "development_events": int(development.late_abd.sum()),
        "test_n": int(len(temporal_test)), "test_events": int(y.sum()),
        "test_performance": point,
        "test_bootstrap_intervals": {k: [float(x) for x in np.percentile(v, [2.5, 97.5])] for k, v in boot.items()},
    }


# Bootstrap stability of standardized coefficients in the full dynamic model.
stability_rows = []
X = cohort[full_dynamic]
y = cohort.late_abd.astype(int).to_numpy()
for replicate in range(N_BOOT):
    idx = RNG.integers(0, len(cohort), len(cohort))
    if np.unique(y[idx]).size < 2:
        continue
    model = pipeline(full_dynamic)
    model.fit(X.iloc[idx], y[idx])
    transformed_names = model.named_steps["prepare"].get_feature_names_out()
    coefficients = model.named_steps["model"].coef_[0]
    record = {"replicate": replicate}
    for name, coefficient in zip(transformed_names, coefficients):
        clean = name.replace("numeric__", "").replace("imputer__", "")
        if clean in full_dynamic:
            record[clean] = float(coefficient)
    stability_rows.append(record)
stability_long = pd.DataFrame(stability_rows).melt(id_vars="replicate", var_name="feature", value_name="coefficient").dropna()
stability = stability_long.groupby("feature").coefficient.agg(
    median="median", low=lambda x: x.quantile(.025), high=lambda x: x.quantile(.975),
    positive_fraction=lambda x: (x > 0).mean(), negative_fraction=lambda x: (x < 0).mean(),
).reset_index()
stability["same_direction_fraction"] = stability[["positive_fraction", "negative_fraction"]].max(axis=1)


# Nonlinear association models using natural cubic splines, compared with linear terms.
association = pd.read_csv(ROOT / "analytic_cohort_with_emar_opioids.csv")
risk = association[association.incident_abd_risk == 1].copy()
adjusters = ["age", "male", "elixhauser_score", "gcs_admission", "other_neurological", "direct_icu_admission", "mh_any"]

def nonlinear_test(exposure, other_exposure=None):
    columns = ["late_abd", exposure] + adjusters + ([other_exposure] if other_exposure else [])
    frame = risk[columns].dropna().copy()
    linear_terms = [exposure] + ([other_exposure] if other_exposure else []) + adjusters
    linear_X = sm.add_constant(frame[linear_terms], has_constant="add")
    linear_fit = sm.GLM(frame.late_abd, linear_X, family=sm.families.Binomial()).fit()
    spline = dmatrix(f"cr(x, df=4) - 1", {"x": frame[exposure]}, return_type="dataframe")
    spline.columns = [f"{exposure}_spline_{i+1}" for i in range(spline.shape[1])]
    spline_X = pd.concat([spline.reset_index(drop=True), frame[([other_exposure] if other_exposure else []) + adjusters].reset_index(drop=True)], axis=1)
    spline_X = sm.add_constant(spline_X, has_constant="add")
    spline_fit = sm.GLM(frame.late_abd.reset_index(drop=True), spline_X, family=sm.families.Binomial()).fit()
    lr = 2 * (spline_fit.llf - linear_fit.llf)
    df_difference = int(spline_fit.df_model - linear_fit.df_model)
    return {
        "n": int(len(frame)), "events": int(frame.late_abd.sum()),
        "linear_aic": float(linear_fit.aic), "spline_aic": float(spline_fit.aic),
        "likelihood_ratio": float(lr), "df": df_difference,
        "nonlinearity_p": float(chi2.sf(max(lr, 0), df_difference)),
    }

nonlinear_results = {
    "pain_mean": nonlinear_test("pain_mean", "log_mme"),
    "log_mme": nonlinear_test("log_mme", "pain_mean"),
}


# Four-panel descriptive trajectory figure using patient-level six-hour summaries.
events = pd.read_csv(ROOT / "value_level_chartevents_7d.csv.gz")
opioids = pd.read_csv(ROOT / "opioid_emar_events_converted.csv")
keys = ["subject_id", "stay_id"]
outcome_map = cohort[keys + ["late_abd"]]
bins = [0, 6, 12, 18, 24]
labels = ["0–6", "6–12", "12–18", "18–24"]

def summarize_domain(domain, value_filter=None):
    frame = events[(events.domain == domain) & events.hours_from_icu.between(0, 24, inclusive="left")].copy()
    if value_filter is not None:
        frame = frame[value_filter(frame.valuenum)]
    frame["interval"] = pd.cut(frame.hours_from_icu, bins=bins, labels=labels, right=False)
    patient = frame.groupby(keys + ["interval"], observed=True).valuenum.mean().reset_index(name="value")
    return patient.merge(outcome_map, on=keys, how="inner")

trajectory_data = {
    "Pain score": summarize_domain("pain", lambda x: x.between(0, 10)),
    "RASS": summarize_domain("rass", lambda x: x.between(-5, 4)),
}
gcs = events[(events.domain == "gcs") & events.hours_from_icu.between(0, 24, inclusive="left")].copy()
gcs["interval"] = pd.cut(gcs.hours_from_icu, bins=bins, labels=labels, right=False)
gcs["component"] = gcs.label.str.replace("GCS - ", "", regex=False)
gcs_patient = gcs.pivot_table(index=keys + ["interval", "charttime"], columns="component", values="valuenum", aggfunc="last").reset_index()
component_cols = [c for c in ["Eye Opening", "Motor Response", "Verbal Response"] if c in gcs_patient]
gcs_patient["gcs_total"] = gcs_patient[component_cols].sum(axis=1, min_count=3)
gcs_patient = gcs_patient[gcs_patient.gcs_total.between(3, 15)]
gcs_summary = gcs_patient.groupby(keys + ["interval"], observed=True).gcs_total.mean().reset_index(name="value").merge(outcome_map, on=keys)
trajectory_data["GCS total"] = gcs_summary

opioids = opioids[opioids.hours_from_icu.between(0, 24, inclusive="left")].copy()
opioids["interval"] = pd.cut(opioids.hours_from_icu, bins=bins, labels=labels, right=False)
grid = outcome_map.assign(_key=1).merge(pd.DataFrame({"interval": pd.Categorical(labels, categories=labels, ordered=True), "_key": 1}), on="_key").drop(columns="_key")
mme = opioids.groupby(keys + ["interval"], observed=True).mme.sum().reset_index(name="value")
mme = grid.merge(mme, on=keys + ["interval"], how="left"); mme["value"] = mme.value.fillna(0)
trajectory_data["Opioid dose, MME"] = mme

def interval_summary(frame):
    rows = []
    for (interval, outcome), group in frame.groupby(["interval", "late_abd"], observed=True):
        values = group.value.dropna().to_numpy(float)
        means = [np.mean(RNG.choice(values, len(values), replace=True)) for _ in range(1000)] if len(values) else [np.nan]
        rows.append({"interval": str(interval), "late_abd": int(outcome), "mean": float(np.mean(values)),
                     "low": float(np.percentile(means, 2.5)), "high": float(np.percentile(means, 97.5)), "n": int(len(values))})
    return pd.DataFrame(rows)

fig, axes = plt.subplots(2, 2, figsize=(8.1, 6.0), sharex=True)
for ax, (title, frame), panel in zip(axes.flat, trajectory_data.items(), ["A", "B", "C", "D"]):
    summary = interval_summary(frame)
    for outcome, color, marker, label in [(0, GREY, "o", "No later event"), (1, BLUE, "D", "Later acute brain dysfunction")]:
        s = summary[summary.late_abd == outcome].set_index("interval").reindex(labels).reset_index()
        x = np.arange(4)
        ax.plot(x, s["mean"], color=color, marker=marker, ms=5.5, lw=1.5, markerfacecolor="white", markeredgewidth=1.3, label=label)
        ax.fill_between(x, s["low"].to_numpy(float), s["high"].to_numpy(float), color=color, alpha=0.12, linewidth=0)
    ax.set_title(f"{panel}  {title}", loc="left", weight="bold")
    ax.set_xticks(np.arange(4), labels)
    ax.grid(axis="y", color=LIGHT_GREY, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Hours after ICU admission")
axes[0, 0].set_ylabel("Mean pain score")
axes[0, 1].set_ylabel("Mean RASS")
axes[1, 0].set_ylabel("Mean GCS total")
axes[1, 1].set_ylabel("Mean MME per patient")
handles, legend_labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, legend_labels, frameon=False, loc="upper center", bbox_to_anchor=(0.67, 0.905), ncol=2, fontsize=8.5)
fig.suptitle("Early clinical trajectories by subsequent acute brain dysfunction", x=0.075, y=0.99, ha="left", weight="bold", fontsize=12)
fig.text(0.075, 0.94, "Patient-level summaries within six-hour intervals; bands are bootstrap 95% confidence intervals", ha="left", color=GREY, fontsize=9)
fig.subplots_adjust(left=0.10, right=0.98, top=0.79, bottom=0.10, hspace=0.42, wspace=0.30)
out = ROOT / "figures"
fig.savefig(out / "Figure_4_Early_Clinical_Trajectories.png", dpi=450, bbox_inches="tight")
fig.savefig(out / "Figure_4_Early_Clinical_Trajectories.svg", bbox_inches="tight")
plt.close(fig)

stability.to_csv(ROOT / "bootstrap_model_stability.csv", index=False)
(ROOT / "advanced_strengthening_results.json").write_text(json.dumps({
    "temporal_validation": temporal_results,
    "nonlinear_exposure_models": nonlinear_results,
    "stability_replicates": int(stability_long.replicate.nunique()),
}, indent=2))
print(json.dumps({"temporal_validation": temporal_results, "nonlinear_exposure_models": nonlinear_results}, indent=2))
print(stability.sort_values("same_direction_fraction", ascending=False).to_string(index=False))
