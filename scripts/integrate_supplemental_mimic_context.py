from pathlib import Path
import os
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ["MIMIC_DATA_DIR"])
sys.path.insert(0, str(ROOT / ".python_deps"))

import numpy as np
import pandas as pd
import statsmodels.api as sm


FILES = [
    "microbiologyevents.csv.gz", "icustays.csv.gz", "patients.csv.gz",
    "admissions.csv.gz", "d_icd_diagnoses.csv.gz", "diagnoses_icd.csv.gz",
    "drgcodes.csv.gz", "ingredientevents.csv.gz", "datetimeevents.csv.gz",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def filtered_csv(name, key, values, usecols=None, dtype=None, chunksize=500_000):
    rows, total = [], 0
    for chunk in pd.read_csv(SOURCE / name, usecols=usecols, dtype=dtype, chunksize=chunksize):
        total += len(chunk)
        hit = chunk[chunk[key].isin(values)]
        if not hit.empty:
            rows.append(hit)
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=usecols)), total


def z(s):
    return (s - s.mean()) / s.std(ddof=0)


cohort = pd.read_csv(ROOT / "analytic_cohort_medication_order_enhanced.csv")
cohort["intime"] = pd.to_datetime(cohort.intime)
cohort["outtime"] = pd.to_datetime(cohort.outtime)
hadm_ids, stay_ids, subject_ids = set(cohort.hadm_id), set(cohort.stay_id), set(cohort.subject_id)

# Authoritative identity/timing reconciliation.
icu, icu_total = filtered_csv("icustays.csv.gz", "stay_id", stay_ids)
icu["intime_source"] = pd.to_datetime(icu.intime)
icu["outtime_source"] = pd.to_datetime(icu.outtime)
timing = cohort[["subject_id", "hadm_id", "stay_id", "intime", "outtime"]].merge(
    icu[["subject_id", "hadm_id", "stay_id", "intime_source", "outtime_source", "first_careunit", "last_careunit", "los"]],
    on=["subject_id", "hadm_id", "stay_id"], how="left", validate="one_to_one")
timing["intime_delta_seconds"] = (timing.intime - timing.intime_source).dt.total_seconds()
timing["outtime_delta_seconds"] = (timing.outtime - timing.outtime_source).dt.total_seconds()

admissions, admissions_total = filtered_csv("admissions.csv.gz", "hadm_id", hadm_ids)
patients, patients_total = filtered_csv("patients.csv.gz", "subject_id", subject_ids)

# Reconstruct diagnosis-based mental-health domains from official descriptions.
dx, diagnoses_total = filtered_csv(
    "diagnoses_icd.csv.gz", "hadm_id", hadm_ids,
    usecols=["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"],
    dtype={"icd_code": str})
dictionary = pd.read_csv(SOURCE / "d_icd_diagnoses.csv.gz", dtype={"icd_code": str})
dx = dx.merge(dictionary, on=["icd_code", "icd_version"], how="left", validate="many_to_one")
title = dx.long_title.fillna("")
patterns = {
    "dx_depression_text": r"depress|dysthymi",
    "dx_psychosis_text": r"psychosis|psychotic|schizophren",
    "dx_alcohol_text": r"alcohol.*(abuse|depend|use|withdraw|intox)|alcoholism",
    "dx_drug_text": r"(opioid|cannabis|sedative|cocaine|stimulant|hallucinogen|inhalant|psychoactive|drug).*(abuse|depend|use|withdraw|intox)",
}
for col, pat in patterns.items():
    dx[col] = title.str.contains(pat, case=False, regex=True)
dx_features = dx.groupby("hadm_id")[list(patterns)].max().reset_index()
dx_features["dx_mh_text_any"] = dx_features[list(patterns)].max(axis=1).astype(int)

# DRG context: retain highest reported severity/mortality and whether text is spine-specific.
drg, drg_total = filtered_csv("drgcodes.csv.gz", "hadm_id", hadm_ids)
drg["drg_spine_text"] = drg.description.fillna("").str.contains(
    r"spin|vertebr|cervic|thorac|lumbar|lumbosacral|intervertebral", case=False, regex=True)
drg_features = drg.groupby("hadm_id").agg(
    drg_row_n=("drg_code", "size"),
    drg_spine_any=("drg_spine_text", "max"),
    drg_severity_max=("drg_severity", "max"),
    drg_mortality_max=("drg_mortality", "max"),
).reset_index()

# Early microbiology is treated only as a care-intensity/infection-suspicion marker.
micro, micro_total = filtered_csv(
    "microbiologyevents.csv.gz", "hadm_id", hadm_ids,
    usecols=["subject_id", "hadm_id", "charttime", "chartdate", "micro_specimen_id", "spec_type_desc", "org_name"])
micro = micro.merge(cohort[["hadm_id", "intime"]], on="hadm_id", how="left", validate="many_to_one")
micro["charttime"] = pd.to_datetime(micro.charttime)
micro["chartdate"] = pd.to_datetime(micro.chartdate)
micro["event_time"] = micro.charttime.fillna(micro.chartdate)
micro["hours_from_icu"] = (micro.event_time - micro.intime).dt.total_seconds() / 3600
micro24 = micro[micro.hours_from_icu.between(0, 24, inclusive="left")].copy()
micro_features = micro24.groupby("hadm_id").agg(
    early_micro_test_n=("micro_specimen_id", "nunique"),
    early_micro_positive=("org_name", lambda s: int(s.notna().any())),
).reset_index()

# Profile ingredient and datetime coverage without assigning unsupported clinical meaning.
ingredients, ingredient_total = filtered_csv(
    "ingredientevents.csv.gz", "stay_id", stay_ids,
    usecols=["stay_id", "starttime", "endtime", "itemid", "amount", "amountuom", "statusdescription", "orderid"])
ingredients = ingredients.merge(cohort[["stay_id", "intime"]], on="stay_id", how="left", validate="many_to_one")
ingredients["starttime"] = pd.to_datetime(ingredients.starttime)
ingredients["hours_from_icu"] = (ingredients.starttime - ingredients.intime).dt.total_seconds() / 3600
ingredient24 = ingredients[ingredients.hours_from_icu.between(0, 24, inclusive="left")]

datetimes, datetime_total = filtered_csv(
    "datetimeevents.csv.gz", "stay_id", stay_ids,
    usecols=["stay_id", "charttime", "itemid", "value", "valueuom"])
datetimes = datetimes.merge(cohort[["stay_id", "intime"]], on="stay_id", how="left", validate="many_to_one")
datetimes["charttime"] = pd.to_datetime(datetimes.charttime)
datetimes["hours_from_icu"] = (datetimes.charttime - datetimes.intime).dt.total_seconds() / 3600
datetime24 = datetimes[datetimes.hours_from_icu.between(0, 24, inclusive="left")]

enhanced = cohort.merge(dx_features, on="hadm_id", how="left", validate="one_to_one")
enhanced = enhanced.merge(drg_features, on="hadm_id", how="left", validate="one_to_one")
enhanced = enhanced.merge(micro_features, on="hadm_id", how="left", validate="one_to_one")
for c in list(patterns) + ["dx_mh_text_any", "drg_spine_any", "early_micro_test_n", "early_micro_positive"]:
    enhanced[c] = enhanced[c].fillna(0).astype(int)
enhanced.to_csv(ROOT / "analytic_cohort_supplemental_context.csv", index=False)

# Parsimonious sensitivity: add DRG severity only; early microbiology is post-admission and
# therefore reported as a sensitivity marker, not a baseline confounder.
model_cols = ["late_abd", "pain_mean", "mh_any", "age", "male", "elixhauser_score",
              "gcs_admission", "other_neurological", "direct_icu_admission", "drg_severity_max"]
m = enhanced.loc[enhanced.incident_abd_risk.eq(1), model_cols].dropna().copy()
for c in ["pain_mean", "age", "elixhauser_score", "gcs_admission", "drg_severity_max"]:
    m[c + "_z"] = z(m[c])
terms = ["pain_mean_z", "mh_any", "age_z", "male", "elixhauser_score_z", "gcs_admission_z",
         "other_neurological", "direct_icu_admission", "drg_severity_max_z"]
fit = sm.GLM(m.late_abd.astype(int), sm.add_constant(m[terms].astype(float), has_constant="add"),
             family=sm.families.Binomial()).fit(cov_type="HC3")
ci = fit.conf_int()
model = {t: {"or": float(np.exp(fit.params[t])), "ci": [float(np.exp(ci.loc[t, 0])), float(np.exp(ci.loc[t, 1]))],
             "p": float(fit.pvalues[t])} for t in terms}

quality = {
    "cohort_n": len(cohort),
    "incident_risk_n": int(enhanced.incident_abd_risk.sum()),
    "incident_events": int(enhanced.loc[enhanced.incident_abd_risk.eq(1), "late_abd"].sum()),
    "source_rows": {"icustays": icu_total, "admissions": admissions_total, "patients": patients_total,
                    "diagnoses_icd": diagnoses_total, "drgcodes": drg_total, "microbiologyevents": micro_total,
                    "ingredientevents": ingredient_total, "datetimeevents": datetime_total},
    "linkage": {"icustays": int(icu.stay_id.nunique()), "admissions": int(admissions.hadm_id.nunique()),
                "patients": int(patients.subject_id.nunique()), "diagnosis_admissions": int(dx.hadm_id.nunique()),
                "drg_admissions": int(drg.hadm_id.nunique())},
    "dictionary_missing_diagnoses": int(dx.long_title.isna().sum()),
    "timing_exact": {"intime": int(timing.intime_delta_seconds.fillna(np.inf).eq(0).sum()),
                     "outtime": int(timing.outtime_delta_seconds.fillna(np.inf).eq(0).sum())},
    "mental_health_reconstruction": {
        "existing_mh_any": int(enhanced.mh_any.sum()), "text_reconstructed_any": int(enhanced.dx_mh_text_any.sum()),
        "agreement_n": int(enhanced.mh_any.eq(enhanced.dx_mh_text_any).sum())},
    "drg": {"covered_admissions": int(drg.hadm_id.nunique()), "spine_text_admissions": int(drg.loc[drg.drg_spine_text, "hadm_id"].nunique()),
            "severity_available": int(enhanced.drg_severity_max.notna().sum())},
    "early_microbiology": {"admissions_tested": int(micro24.hadm_id.nunique()),
                           "admissions_positive": int(micro24.loc[micro24.org_name.notna(), "hadm_id"].nunique())},
    "early_ingredientevents": {"stays": int(ingredient24.stay_id.nunique()), "rows": len(ingredient24)},
    "early_datetimeevents": {"stays": int(datetime24.stay_id.nunique()), "rows": len(datetime24)},
    "drg_sensitivity_model": {"n": len(m), "events": int(m.late_abd.sum()), "estimates": model},
}

(ROOT / "supplemental_context_results.json").write_text(json.dumps(quality, indent=2))
(ROOT / "supplemental_context_source_checksums.sha256").write_text(
    "\n".join(f"{sha256(SOURCE / f)}  {f}" for f in FILES) + "\n")
print(json.dumps(quality, indent=2))
