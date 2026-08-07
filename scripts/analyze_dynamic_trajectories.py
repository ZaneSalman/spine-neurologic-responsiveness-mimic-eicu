from pathlib import Path
import json
import sys
import warnings

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".python_deps"))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RNG = np.random.default_rng(20260802)
N_BOOT = 1000


def patient_slope(group, value_col):
    x = group["hours_from_icu"].to_numpy(float)
    y = group[value_col].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(y) < 2 or np.ptp(x) == 0:
        return np.nan
    return np.polyfit(x, y, 1)[0] * 12.0


def calibration_slope(y, probability):
    probability = np.clip(np.asarray(probability), 1e-6, 1 - 1e-6)
    logit = np.log(probability / (1 - probability)).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        return np.nan
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    model.fit(logit, y)
    return float(model.coef_[0, 0])


def metric_set(y, probability):
    return {
        "auroc": float(roc_auc_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "calibration_slope": calibration_slope(y, probability),
    }


def make_pipeline(columns):
    prep = ColumnTransformer(
        [("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), columns)],
        remainder="drop",
    )
    return Pipeline([
        ("prepare", prep),
        ("model", LogisticRegression(C=0.1, penalty="l2", solver="liblinear", max_iter=2000)),
    ])


def repeated_cv_validate(frame, outcome, columns):
    X, y = frame[columns], frame[outcome].astype(int).to_numpy()
    base_model = make_pipeline(columns)
    base_model.fit(X, y)
    apparent_probability = base_model.predict_proba(X)[:, 1]
    apparent = metric_set(y, apparent_probability)
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=20260802)
    prediction_sum = np.zeros(len(frame))
    prediction_n = np.zeros(len(frame))
    for train_idx, test_idx in splitter.split(X, y):
        model = clone(base_model)
        model.fit(X.iloc[train_idx], y[train_idx])
        prediction_sum[test_idx] += model.predict_proba(X.iloc[test_idx])[:, 1]
        prediction_n[test_idx] += 1
    cv_probability = prediction_sum / prediction_n
    validated = metric_set(y, cv_probability)
    boot_metrics = {"auroc": [], "brier": [], "calibration_slope": []}
    n = len(frame)
    for _ in range(N_BOOT):
        idx = RNG.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        sampled = metric_set(y[idx], cv_probability[idx])
        for key in boot_metrics:
            boot_metrics[key].append(sampled[key])
    intervals = {
        key: [float(x) for x in np.nanpercentile(boot_metrics[key], [2.5, 97.5])]
        for key in boot_metrics
    }
    return apparent, validated, intervals, cv_probability


cohort = pd.read_csv(ROOT / "analytic_cohort_with_emar_opioids.csv")
events = pd.read_csv(ROOT / "value_level_chartevents_7d.csv.gz")
opioids = pd.read_csv(ROOT / "opioid_emar_events_converted.csv")
emar = pd.read_csv(ROOT / "cohort_emar_48h.csv.gz")

keys = ["subject_id", "stay_id"]
first24 = events[(events.hours_from_icu >= 0) & (events.hours_from_icu < 24)].copy()

pain = first24[(first24.domain == "pain") & first24.valuenum.between(0, 10)].copy()
pain_features = pain.groupby(keys).apply(
    lambda g: pd.Series({
        "pain_slope_12h": patient_slope(g, "valuenum"),
        "pain_early_mean": g.loc[g.hours_from_icu < 12, "valuenum"].mean(),
        "pain_late_mean": g.loc[g.hours_from_icu >= 12, "valuenum"].mean(),
    }), include_groups=False,
).reset_index()
pain_features["pain_change_12h"] = pain_features.pain_late_mean - pain_features.pain_early_mean

rass = first24[(first24.domain == "rass") & first24.valuenum.between(-5, 4)].copy()
rass_features = rass.groupby(keys).apply(
    lambda g: pd.Series({
        "rass_slope_12h": patient_slope(g, "valuenum"),
        "rass_min_24h": g.valuenum.min(),
        "rass_n_24h": g.valuenum.notna().sum(),
    }), include_groups=False,
).reset_index()

gcs = first24[first24.domain == "gcs"].copy()
gcs_wide = gcs.pivot_table(index=keys + ["charttime", "hours_from_icu"], columns="label", values="valuenum", aggfunc="last").reset_index()
component_columns = [c for c in gcs_wide.columns if str(c).startswith("GCS -")]
gcs_wide["gcs_total"] = gcs_wide[component_columns].sum(axis=1, min_count=3)
gcs_wide = gcs_wide[gcs_wide.gcs_total.between(3, 15)]
gcs_features = gcs_wide.groupby(keys).apply(
    lambda g: pd.Series({
        "gcs_slope_12h": patient_slope(g, "gcs_total"),
        "gcs_min_24h": g.gcs_total.min(),
        "gcs_n_24h": g.gcs_total.notna().sum(),
    }), include_groups=False,
).reset_index()

opioids = opioids[(opioids.hours_from_icu >= 0) & (opioids.hours_from_icu < 24)].copy()
opioid_features = opioids.groupby(keys).apply(
    lambda g: pd.Series({
        "mme_first12": g.loc[g.hours_from_icu < 12, "mme"].sum(min_count=1),
        "mme_second12": g.loc[g.hours_from_icu >= 12, "mme"].sum(min_count=1),
        "opioid_admin_first12": (g.hours_from_icu < 12).sum(),
        "opioid_admin_second12": (g.hours_from_icu >= 12).sum(),
    }), include_groups=False,
).reset_index()
for col in ["mme_first12", "mme_second12", "opioid_admin_first12", "opioid_admin_second12"]:
    opioid_features[col] = opioid_features[col].fillna(0)
opioid_features["log_mme_change_12h"] = np.log1p(opioid_features.mme_second12) - np.log1p(opioid_features.mme_first12)
opioid_features["opioid_count_change_12h"] = opioid_features.opioid_admin_second12 - opioid_features.opioid_admin_first12

eligible_event = emar.event_txt.fillna("").str.lower().str.contains(
    r"administered|started|restarted|bolus from|applied", regex=True
)
sedative_pattern = r"propofol|dexmedetomidine|precedex|midazolam|versed|lorazepam|ativan|ketamine"
sed = emar[
    eligible_event
    & emar.medication.fillna("").str.lower().str.contains(sedative_pattern, regex=True)
    & emar.hours_from_icu.between(0, 24, inclusive="left")
].copy()
sedative_features = sed.groupby(keys).apply(
    lambda g: pd.Series({
        "sedative_any_24h": 1,
        "sedative_event_n_24h": g.emar_id.nunique(),
        "sedative_first12_n": g.loc[g.hours_from_icu < 12, "emar_id"].nunique(),
        "sedative_second12_n": g.loc[g.hours_from_icu >= 12, "emar_id"].nunique(),
    }), include_groups=False,
).reset_index()
sedative_features["sedative_count_change_12h"] = sedative_features.sedative_second12_n - sedative_features.sedative_first12_n

analytic = cohort.merge(pain_features, on=keys, how="left")
analytic = analytic.merge(rass_features, on=keys, how="left")
analytic = analytic.merge(gcs_features, on=keys, how="left")
analytic = analytic.merge(opioid_features, on=keys, how="left")
analytic = analytic.merge(sedative_features, on=keys, how="left")
for col in ["mme_first12", "mme_second12", "opioid_admin_first12", "opioid_admin_second12", "log_mme_change_12h", "opioid_count_change_12h", "sedative_any_24h", "sedative_event_n_24h", "sedative_first12_n", "sedative_second12_n", "sedative_count_change_12h"]:
    analytic[col] = analytic[col].fillna(0)

risk = analytic[analytic.incident_abd_risk == 1].copy()
baseline = ["age", "male", "elixhauser_score", "gcs_admission", "other_neurological", "direct_icu_admission", "mh_any"]
static = baseline + ["pain_mean", "log_mme"]
dynamic = static + ["pain_slope_12h", "log_mme_change_12h", "sedative_event_n_24h", "rass_slope_12h", "gcs_slope_12h"]

model_results = {}
probabilities = risk[keys + ["late_abd"]].copy()
for name, columns in [("baseline", baseline), ("static_pain_opioid", static), ("dynamic_trajectory", dynamic)]:
    apparent, validated, intervals, probability = repeated_cv_validate(risk, "late_abd", columns)
    model_results[name] = {
        "features": columns,
        "n": int(len(risk)),
        "events": int(risk.late_abd.sum()),
        "apparent": apparent,
        "repeated_5fold_cv": validated,
        "patient_bootstrap_interval": intervals,
    }
    probabilities[name + "_probability"] = probability

model_results["incremental_change"] = {
    "static_minus_baseline_cv_auroc": model_results["static_pain_opioid"]["repeated_5fold_cv"]["auroc"] - model_results["baseline"]["repeated_5fold_cv"]["auroc"],
    "dynamic_minus_static_cv_auroc": model_results["dynamic_trajectory"]["repeated_5fold_cv"]["auroc"] - model_results["static_pain_opioid"]["repeated_5fold_cv"]["auroc"],
    "dynamic_minus_baseline_cv_auroc": model_results["dynamic_trajectory"]["repeated_5fold_cv"]["auroc"] - model_results["baseline"]["repeated_5fold_cv"]["auroc"],
    "dynamic_minus_static_cv_brier": model_results["dynamic_trajectory"]["repeated_5fold_cv"]["brier"] - model_results["static_pain_opioid"]["repeated_5fold_cv"]["brier"],
}

# Paired patient-level bootstrap intervals for incremental predictive performance.
y = risk.late_abd.astype(int).to_numpy()
paired = {"dynamic_minus_static_auroc": [], "dynamic_minus_static_brier": [], "dynamic_minus_baseline_auroc": []}
for _ in range(N_BOOT):
    idx = RNG.integers(0, len(risk), len(risk))
    if len(np.unique(y[idx])) < 2:
        continue
    b = probabilities.baseline_probability.to_numpy()[idx]
    s = probabilities.static_pain_opioid_probability.to_numpy()[idx]
    d = probabilities.dynamic_trajectory_probability.to_numpy()[idx]
    paired["dynamic_minus_static_auroc"].append(roc_auc_score(y[idx], d) - roc_auc_score(y[idx], s))
    paired["dynamic_minus_static_brier"].append(brier_score_loss(y[idx], d) - brier_score_loss(y[idx], s))
    paired["dynamic_minus_baseline_auroc"].append(roc_auc_score(y[idx], d) - roc_auc_score(y[idx], b))
model_results["incremental_change"]["paired_bootstrap_intervals"] = {
    key: [float(x) for x in np.percentile(values, [2.5, 97.5])] for key, values in paired.items()
}

quality = {
    "risk_cohort_n": int(len(risk)),
    "events": int(risk.late_abd.sum()),
    "feature_missingness": {c: float(risk[c].isna().mean()) for c in dynamic},
    "trajectory_coverage": {
        "pain_slope": int(risk.pain_slope_12h.notna().sum()),
        "rass_slope": int(risk.rass_slope_12h.notna().sum()),
        "gcs_slope": int(risk.gcs_slope_12h.notna().sum()),
        "eMAR_auditable": int(risk.emar_auditable.sum()),
        "any_sedative": int((risk.sedative_event_n_24h > 0).sum()),
    },
    "sedative_events": int(sed.emar_id.nunique()),
    "sedative_medications": sed.medication.value_counts().to_dict(),
}

risk.to_csv(ROOT / "analytic_cohort_dynamic_trajectories.csv", index=False)
probabilities.to_csv(ROOT / "trajectory_model_predictions.csv", index=False)
(ROOT / "trajectory_model_results.json").write_text(json.dumps(model_results, indent=2))
(ROOT / "trajectory_data_quality.json").write_text(json.dumps(quality, indent=2))
print(json.dumps(model_results, indent=2))
print(json.dumps(quality, indent=2))
