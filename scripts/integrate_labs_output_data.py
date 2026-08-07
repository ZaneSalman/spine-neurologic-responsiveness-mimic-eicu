from pathlib import Path
import os
import json
import sys
import warnings

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ["MIMIC_DATA_DIR"])
sys.path.insert(0, str(ROOT / ".python_deps"))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 20260802
N_BOOT = 1000
RNG = np.random.default_rng(SEED)

# Clinically interpretable first-24-hour candidates selected before outcome modeling.
LAB_MAP = {
    50813: "lactate", 52442: "lactate", 53154: "lactate",
    50820: "ph", 50818: "pco2",
    50868: "anion_gap", 52500: "anion_gap",
    50882: "bicarbonate", 50912: "creatinine", 52546: "creatinine",
    50931: "glucose", 52569: "glucose", 50809: "glucose",
    50971: "potassium", 52610: "potassium",
    50983: "sodium", 52623: "sodium",
    51006: "bun", 52647: "bun",
    51222: "hemoglobin", 50811: "hemoglobin", 51640: "hemoglobin",
    51265: "platelets", 53189: "platelets",
    51301: "wbc", 51755: "wbc", 51756: "wbc",
}
VALID = {
    "lactate": (0.1, 30), "ph": (6.5, 8.0), "pco2": (5, 150),
    "anion_gap": (0, 60), "bicarbonate": (2, 60), "creatinine": (0.1, 20),
    "glucose": (10, 1500), "potassium": (1, 10), "sodium": (90, 190),
    "bun": (1, 250), "hemoglobin": (2, 25), "platelets": (1, 2000),
    "wbc": (0.1, 200),
}
URINE_ITEMIDS = {226557, 226558, 226559, 226560, 226561, 226563, 226564,
                  226565, 226567, 226584, 226627, 226631}


def summarize_lab(group, name):
    values = group.valuenum.to_numpy(float)
    result = {f"{name}_n_24h": len(values), f"{name}_median_24h": np.median(values)}
    if name in {"hemoglobin", "platelets", "bicarbonate", "ph"}:
        result[f"{name}_worst_24h"] = np.min(values)
    elif name in {"sodium", "potassium", "glucose"}:
        target = {"sodium": 140, "potassium": 4, "glucose": 110}[name]
        result[f"{name}_worst_24h"] = values[np.argmax(np.abs(values - target))]
    else:
        result[f"{name}_worst_24h"] = np.max(values)
    return pd.Series(result)


def model_pipeline(columns):
    prep = ColumnTransformer([("numeric", Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ]), columns)])
    return Pipeline([("prepare", prep), ("model", LogisticRegression(
        C=0.1, penalty="l2", solver="liblinear", max_iter=2000, random_state=SEED))])


def cv_metrics(frame, columns):
    frame = frame.reset_index(drop=True)
    X = frame[columns]
    y = frame.late_abd.astype(int).to_numpy()
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=SEED)
    total = np.zeros(len(frame)); count = np.zeros(len(frame))
    for train, test in splitter.split(X, y):
        model = clone(model_pipeline(columns))
        model.fit(X.iloc[train], y[train])
        total[test] += model.predict_proba(X.iloc[test])[:, 1]
        count[test] += 1
    p = total / count
    point = {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
             "brier": brier_score_loss(y, p)}
    boot = {k: [] for k in point}
    paired_delta = {"auroc": [], "auprc": [], "brier": []}
    for _ in range(N_BOOT):
        idx = RNG.integers(0, len(y), len(y))
        if np.unique(y[idx]).size < 2:
            continue
        boot["auroc"].append(roc_auc_score(y[idx], p[idx]))
        boot["auprc"].append(average_precision_score(y[idx], p[idx]))
        boot["brier"].append(brier_score_loss(y[idx], p[idx]))
    return {
        "n": len(y), "events": int(y.sum()),
        **{k: float(v) for k, v in point.items()},
        "intervals": {k: [float(x) for x in np.percentile(v, [2.5, 97.5])] for k, v in boot.items()},
        "predictions": p,
    }


cohort = pd.read_csv(ROOT / "analytic_cohort_procedure_enhanced.csv")
dynamic = pd.read_csv(ROOT / "analytic_cohort_dynamic_trajectories.csv")
cohort["intime"] = pd.to_datetime(cohort.intime)
timing_hadm = cohort[["hadm_id", "intime"]].drop_duplicates("hadm_id")
timing_stay = cohort[["stay_id", "intime"]].drop_duplicates("stay_id")
hadm_ids = set(timing_hadm.hadm_id)
stay_ids = set(timing_stay.stay_id)

lab_frames = []
lab_total = 0
for chunk in pd.read_csv(
    SOURCE / "labevents.csv.gz", chunksize=750_000,
    usecols=["hadm_id", "itemid", "charttime", "valuenum", "valueuom", "flag"],
):
    lab_total += len(chunk)
    chunk = chunk[chunk.hadm_id.isin(hadm_ids) & chunk.itemid.isin(LAB_MAP)]
    if chunk.empty:
        continue
    chunk = chunk.merge(timing_hadm, on="hadm_id", how="inner", validate="many_to_one")
    chunk["charttime"] = pd.to_datetime(chunk.charttime)
    chunk["hours_from_icu"] = (chunk.charttime - chunk.intime).dt.total_seconds() / 3600
    chunk = chunk[chunk.hours_from_icu.between(0, 24, inclusive="left") & chunk.valuenum.notna()]
    if not chunk.empty:
        lab_frames.append(chunk)

labs = pd.concat(lab_frames, ignore_index=True)
labs["lab"] = labs.itemid.map(LAB_MAP)
valid_mask = np.zeros(len(labs), dtype=bool)
for name, (lo, hi) in VALID.items():
    valid_mask |= (labs.lab.eq(name) & labs.valuenum.between(lo, hi))
labs_valid = labs[valid_mask].copy()

summaries = []
for (hadm_id, lab), group in labs_valid.groupby(["hadm_id", "lab"]):
    row = {"hadm_id": hadm_id}
    row.update(summarize_lab(group, lab).to_dict())
    summaries.append(row)
lab_features = pd.DataFrame(summaries).groupby("hadm_id", as_index=False).first()

output_frames = []
output_total = 0
for chunk in pd.read_csv(
    SOURCE / "outputevents.csv.gz", chunksize=500_000,
    usecols=["stay_id", "charttime", "itemid", "value", "valueuom"],
):
    output_total += len(chunk)
    chunk = chunk[chunk.stay_id.isin(stay_ids) & chunk.itemid.isin(URINE_ITEMIDS)]
    if chunk.empty:
        continue
    chunk = chunk.merge(timing_stay, on="stay_id", how="inner", validate="many_to_one")
    chunk["charttime"] = pd.to_datetime(chunk.charttime)
    chunk["hours_from_icu"] = (chunk.charttime - chunk.intime).dt.total_seconds() / 3600
    chunk = chunk[chunk.hours_from_icu.between(0, 24, inclusive="left")]
    chunk = chunk[chunk.value.between(0, 5000) & chunk.valueuom.eq("mL")]
    if not chunk.empty:
        output_frames.append(chunk)

outputs = pd.concat(output_frames, ignore_index=True)
urine = outputs.groupby("stay_id").agg(
    urine_output_ml_24h=("value", "sum"), urine_event_n_24h=("value", "size")
).reset_index()
urine["log_urine_output_24h"] = np.log1p(urine.urine_output_ml_24h)

enhanced = cohort.merge(lab_features, on="hadm_id", how="left", validate="one_to_one")
enhanced = enhanced.merge(urine, on="stay_id", how="left", validate="one_to_one")
enhanced["lab_types_observed_24h"] = enhanced[[c for c in enhanced if c.endswith("_n_24h") and not c.startswith("urine")]].notna().sum(axis=1)
enhanced.to_csv(ROOT / "analytic_cohort_labs_output_enhanced.csv", index=False)

model_data = dynamic.merge(
    enhanced[["subject_id", "stay_id"] + [c for c in enhanced.columns if c.endswith("_worst_24h")] +
             ["log_urine_output_24h", "urine_event_n_24h", "lab_types_observed_24h"]],
    on=["subject_id", "stay_id"], how="left", validate="one_to_one")

base = ["age", "male", "elixhauser_score", "gcs_admission", "other_neurological",
        "direct_icu_admission", "mh_any"]
full = base + ["pain_mean", "log_mme", "pain_slope_12h", "log_mme_change_12h",
               "sedative_event_n_24h", "rass_slope_12h", "gcs_slope_12h"]
physiology = ["bun_worst_24h", "creatinine_worst_24h", "sodium_worst_24h",
              "bicarbonate_worst_24h", "glucose_worst_24h", "hemoglobin_worst_24h",
              "platelets_worst_24h", "wbc_worst_24h", "lactate_worst_24h",
              "ph_worst_24h", "log_urine_output_24h", "lab_types_observed_24h"]

frames = {
    "original": model_data,
    "procedure_confirmed": model_data.merge(
        cohort[["subject_id", "stay_id", "procedure_confirmed"]],
        on=["subject_id", "stay_id"], validate="one_to_one").query("procedure_confirmed == 1"),
}
results = {}
prediction_rows = []
for cohort_name, frame in frames.items():
    frame = frame[frame.incident_abd_risk == 1].copy()
    for model_name, columns in [("baseline", base), ("full_dynamic", full),
                                ("full_dynamic_physiology", full + physiology)]:
        result = cv_metrics(frame, columns)
        prediction_rows.extend({"cohort": cohort_name, "model": model_name,
                                "subject_id": sid, "stay_id": stay, "late_abd": outcome,
                                "predicted_probability": probability}
                               for sid, stay, outcome, probability in zip(
                                   frame.subject_id, frame.stay_id, frame.late_abd,
                                   result.pop("predictions")))
        results[f"{cohort_name}__{model_name}"] = result

prediction_frame = pd.DataFrame(prediction_rows)
paired_comparisons = {}
for cohort_name in frames:
    wide = prediction_frame[prediction_frame.cohort.eq(cohort_name)].pivot(
        index=["subject_id", "stay_id", "late_abd"], columns="model",
        values="predicted_probability").reset_index()
    y = wide.late_abd.to_numpy(int)
    a = wide.full_dynamic.to_numpy(float)
    b = wide.full_dynamic_physiology.to_numpy(float)
    observed = {
        "delta_auroc": roc_auc_score(y, b) - roc_auc_score(y, a),
        "delta_auprc": average_precision_score(y, b) - average_precision_score(y, a),
        "delta_brier": brier_score_loss(y, b) - brier_score_loss(y, a),
    }
    distributions = {k: [] for k in observed}
    for _ in range(N_BOOT):
        idx = RNG.integers(0, len(y), len(y))
        if np.unique(y[idx]).size < 2:
            continue
        distributions["delta_auroc"].append(roc_auc_score(y[idx], b[idx]) - roc_auc_score(y[idx], a[idx]))
        distributions["delta_auprc"].append(average_precision_score(y[idx], b[idx]) - average_precision_score(y[idx], a[idx]))
        distributions["delta_brier"].append(brier_score_loss(y[idx], b[idx]) - brier_score_loss(y[idx], a[idx]))
    paired_comparisons[cohort_name] = {
        k: {"estimate": float(v), "ci": [float(x) for x in np.percentile(distributions[k], [2.5, 97.5])]}
        for k, v in observed.items()
    }

quality = {
    "source_rows": {"labevents": lab_total, "outputevents": output_total},
    "matched_early_rows": {"candidate_labevents_before_range_filter": len(labs),
                           "candidate_labevents_valid": len(labs_valid),
                           "urine_outputevents_valid": len(outputs)},
    "coverage": {
        "cohort_admissions_any_candidate_lab": int(labs_valid.hadm_id.nunique()),
        "cohort_stays_any_urine_output": int(outputs.stay_id.nunique()),
        "incident_risk_n": int(model_data.incident_abd_risk.sum()),
        "incident_risk_events": int(model_data.loc[model_data.incident_abd_risk.eq(1), "late_abd"].sum()),
    },
    "invalid_candidate_lab_rows_removed": int(len(labs) - len(labs_valid)),
    "lab_feature_coverage": {lab: int(labs_valid.loc[labs_valid.lab.eq(lab), "hadm_id"].nunique())
                             for lab in sorted(labs_valid.lab.unique())},
    "lab_units": {lab: sorted(labs_valid.loc[labs_valid.lab.eq(lab), "valueuom"].dropna().astype(str).unique().tolist())
                  for lab in sorted(labs_valid.lab.unique())},
    "timing": "All predictors summarized from [ICU intime, ICU intime + 24 hours).",
    "urine_definition": "Sum of positive mL values from urinary output item IDs; GU irrigant-out excluded.",
}

prediction_frame.to_csv(ROOT / "lab_output_prediction_probabilities.csv", index=False)
(ROOT / "lab_output_results.json").write_text(json.dumps({"quality": quality, "prediction": results, "paired_comparisons": paired_comparisons}, indent=2))
print(json.dumps({"quality": quality, "prediction": results, "paired_comparisons": paired_comparisons}, indent=2))
