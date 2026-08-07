from pathlib import Path
import json
import sys
import warnings

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".python_deps"))

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 20260802
N_BOOT = 1000
RNG = np.random.default_rng(SEED)


def make_pipeline(columns):
    preparation = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), columns)
    ])
    return Pipeline([
        ("prepare", preparation),
        ("model", LogisticRegression(C=0.1, penalty="l2", solver="liblinear", max_iter=2000)),
    ])


def calibration_parameters(y, probability):
    p = np.clip(np.asarray(probability), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    fit = sm.GLM(np.asarray(y), sm.add_constant(logit), family=sm.families.Binomial()).fit()
    return float(fit.params[0]), float(fit.params[1])


def metrics(y, probability, threshold=None):
    y = np.asarray(y, dtype=int)
    p = np.asarray(probability, dtype=float)
    intercept, slope = calibration_parameters(y, p)
    if threshold is None:
        threshold = float(y.mean())
    predicted = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "observed_expected_ratio": float(y.sum() / p.sum()),
        "threshold": float(threshold),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else np.nan,
        "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "positive_predictive_value": float(tp / (tp + fp)) if tp + fp else np.nan,
        "negative_predictive_value": float(tn / (tn + fn)) if tn + fn else np.nan,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def repeated_cv(frame, outcome, columns):
    working = frame.loc[frame[outcome].notna()].reset_index(drop=True)
    X = working[columns]
    y = working[outcome].astype(int).to_numpy()
    if y.sum() < 5 or (len(y) - y.sum()) < 5:
        return None
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=SEED)
    prediction_sum = np.zeros(len(working))
    prediction_n = np.zeros(len(working))
    base = make_pipeline(columns)
    for train, test in splitter.split(X, y):
        model = clone(base)
        model.fit(X.iloc[train], y[train])
        prediction_sum[test] += model.predict_proba(X.iloc[test])[:, 1]
        prediction_n[test] += 1
    probability = prediction_sum / prediction_n
    observed = metrics(y, probability)
    samples = {k: [] for k in ["auroc", "auprc", "brier", "calibration_intercept", "calibration_slope", "observed_expected_ratio"]}
    for _ in range(N_BOOT):
        idx = RNG.integers(0, len(y), len(y))
        if np.unique(y[idx]).size < 2:
            continue
        boot = metrics(y[idx], probability[idx], threshold=observed["threshold"])
        for key in samples:
            samples[key].append(boot[key])
    intervals = {key: [float(x) for x in np.nanpercentile(value, [2.5, 97.5])] for key, value in samples.items()}
    result = {
        "n": int(len(y)),
        "events": int(y.sum()),
        "event_prevalence": float(y.mean()),
        "features": columns,
        "cross_validated": observed,
        "bootstrap_intervals": intervals,
    }
    predictions = working[["subject_id", "stay_id"]].copy()
    predictions["outcome"] = y
    predictions["probability"] = probability
    return result, predictions


cohort = pd.read_csv(ROOT / "analytic_cohort_dynamic_trajectories.csv")
events = pd.read_csv(ROOT / "value_level_chartevents_7d.csv.gz")

positive_delirium = events[(events.label == "Delirium assessment") & (events.value == "Positive")]
coma = events[(events.domain == "rass") & (events.valuenum <= -4)]

def stay_set(frame, lo, hi=168):
    return set(frame[frame.hours_from_icu.between(lo, hi, inclusive="both")].stay_id.astype(int))

delirium_0_36 = stay_set(positive_delirium, 0, 36)
coma_0_36 = stay_set(coma, 0, 36)
abd_0_36 = delirium_0_36 | coma_0_36
abd_36_168 = stay_set(positive_delirium, 36, 168) | stay_set(coma, 36, 168)
cohort["delayed36_risk"] = (~cohort.stay_id.isin(abd_0_36)).astype(int)
cohort["abd_36_168"] = cohort.stay_id.isin(abd_36_168).astype(int)

first24 = events[events.hours_from_icu.between(0, 24, inclusive="left")]
assessment_counts = first24.groupby(["subject_id", "stay_id", "domain"]).size().unstack(fill_value=0).reset_index()
for domain in ["pain", "rass", "gcs", "delirium"]:
    if domain not in assessment_counts:
        assessment_counts[domain] = 0
assessment_counts = assessment_counts.rename(columns={d: f"{d}_assessment_n_24h" for d in ["pain", "rass", "gcs", "delirium"]})
cohort = cohort.merge(assessment_counts, on=["subject_id", "stay_id"], how="left")
for column in [f"{d}_assessment_n_24h" for d in ["pain", "rass", "gcs", "delirium"]]:
    cohort[column] = cohort[column].fillna(0)

baseline = ["age", "male", "elixhauser_score", "gcs_admission", "other_neurological", "direct_icu_admission", "mh_any"]
static = baseline + ["pain_mean", "log_mme"]
pain_dynamic = static + ["pain_slope_12h"]
medication_dynamic = static + ["log_mme_change_12h", "sedative_event_n_24h"]
neurologic_dynamic = static + ["rass_slope_12h", "gcs_slope_12h"]
full_dynamic = static + ["pain_slope_12h", "log_mme_change_12h", "sedative_event_n_24h", "rass_slope_12h", "gcs_slope_12h"]
measurement_counts = [f"{d}_assessment_n_24h" for d in ["pain", "rass", "gcs", "delirium"]]
full_plus_intensity = full_dynamic + measurement_counts

analyses = {}
prediction_frames = []

primary = cohort[cohort.incident_abd_risk == 1].copy()
models = {
    "baseline": baseline,
    "static_pain_opioid": static,
    "dynamic_pain": pain_dynamic,
    "dynamic_medication": medication_dynamic,
    "dynamic_neurologic": neurologic_dynamic,
    "full_dynamic": full_dynamic,
    "full_dynamic_plus_measurement_intensity": full_plus_intensity,
}
for name, columns in models.items():
    fitted = repeated_cv(primary, "late_abd", columns)
    if fitted:
        result, predictions = fitted
        analyses[f"primary__{name}"] = result
        predictions["analysis"] = f"primary__{name}"
        prediction_frames.append(predictions)

outcome_specs = {
    "delirium_only": (cohort[cohort.incident_delirium_risk == 1].copy(), "late_delirium"),
    "coma_only": (cohort[cohort.incident_coma_risk == 1].copy(), "late_coma"),
    "delayed_36h_landmark": (cohort[cohort.delayed36_risk == 1].copy(), "abd_36_168"),
    "minimum_48h_observation": (primary[primary.los_hours >= 48].copy(), "late_abd"),
}
for name, (frame, outcome) in outcome_specs.items():
    for model_name, columns in [("baseline", baseline), ("full_dynamic", full_dynamic)]:
        fitted = repeated_cv(frame, outcome, columns)
        if fitted:
            result, predictions = fitted
            analyses[f"{name}__{model_name}"] = result
            predictions["analysis"] = f"{name}__{model_name}"
            prediction_frames.append(predictions)

# Paired bootstrap differences use the same out-of-fold patients within the primary analysis.
predictions_all = pd.concat(prediction_frames, ignore_index=True)
primary_wide = predictions_all[predictions_all.analysis.str.startswith("primary__")].pivot(
    index=["subject_id", "stay_id", "outcome"], columns="analysis", values="probability"
).reset_index()
comparisons = {}
for comparator in ["primary__static_pain_opioid", "primary__dynamic_pain", "primary__dynamic_medication", "primary__dynamic_neurologic", "primary__full_dynamic", "primary__full_dynamic_plus_measurement_intensity"]:
    reference = "primary__baseline"
    y = primary_wide.outcome.to_numpy(int)
    p_ref = primary_wide[reference].to_numpy(float)
    p_new = primary_wide[comparator].to_numpy(float)
    point = {
        "delta_auroc": float(roc_auc_score(y, p_new) - roc_auc_score(y, p_ref)),
        "delta_auprc": float(average_precision_score(y, p_new) - average_precision_score(y, p_ref)),
        "delta_brier": float(brier_score_loss(y, p_new) - brier_score_loss(y, p_ref)),
    }
    boot = {key: [] for key in point}
    for _ in range(N_BOOT):
        idx = RNG.integers(0, len(y), len(y))
        if np.unique(y[idx]).size < 2:
            continue
        boot["delta_auroc"].append(roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_ref[idx]))
        boot["delta_auprc"].append(average_precision_score(y[idx], p_new[idx]) - average_precision_score(y[idx], p_ref[idx]))
        boot["delta_brier"].append(brier_score_loss(y[idx], p_new[idx]) - brier_score_loss(y[idx], p_ref[idx]))
    comparisons[comparator.replace("primary__", "")] = {
        **point,
        "bootstrap_intervals": {k: [float(x) for x in np.percentile(v, [2.5, 97.5])] for k, v in boot.items()},
    }

summary_rows = []
for name, result in analyses.items():
    row = {"analysis": name, "n": result["n"], "events": result["events"]}
    row.update({k: v for k, v in result["cross_validated"].items() if k != "confusion_matrix"})
    row.update({f"{k}_low": v[0] for k, v in result["bootstrap_intervals"].items()})
    row.update({f"{k}_high": v[1] for k, v in result["bootstrap_intervals"].items()})
    row.update({f"cm_{k}": v for k, v in result["cross_validated"]["confusion_matrix"].items()})
    summary_rows.append(row)

pd.DataFrame(summary_rows).to_csv(ROOT / "enhanced_prediction_results.csv", index=False)
predictions_all.to_csv(ROOT / "enhanced_prediction_probabilities.csv", index=False)
(ROOT / "enhanced_validation_results.json").write_text(json.dumps({
    "analysis": analyses,
    "incremental_comparisons_vs_baseline": comparisons,
    "pipeline_audit": {
        "preprocessing_within_training_folds": True,
        "imputation_within_training_folds": True,
        "scaling_within_training_folds": True,
        "hyperparameter_tuning_performed": False,
        "nested_cross_validation_needed": False,
        "reason": "The ridge penalty C=0.1 was fixed before validation; no data-driven tuning or feature selection occurred outside folds.",
    },
}, indent=2))

print(pd.DataFrame(summary_rows)[["analysis", "n", "events", "auroc", "auprc", "brier", "calibration_intercept", "calibration_slope"]].to_string(index=False))
print(json.dumps(comparisons, indent=2))
