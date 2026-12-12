from pathlib import Path
import json, sys, warnings
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".python_deps"))
import numpy as np
import pandas as pd
import statsmodels.api as sm
warnings.filterwarnings("ignore")

def z(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd else 0.0

def fit(frame, outcome, cluster=None):
    cols = [outcome, "age", "male", "gcs_first", "database"] + (["site"] if cluster else [])
    x = frame[cols].dropna().copy()
    x["age_z"] = x.groupby("database").age.transform(z)
    x["gcs_z"] = x.groupby("database").gcs_first.transform(z)
    x["eicu"] = x.database.eq("eICU").astype(int)
    terms = ["gcs_z", "age_z", "male"] + (["eicu"] if x.database.nunique() > 1 else [])
    model = sm.GLM(x[outcome].astype(int), sm.add_constant(x[terms], has_constant="add"), family=sm.families.Binomial())
    result = model.fit(cov_type="cluster", cov_kwds={"groups": x[cluster]}) if cluster else model.fit(cov_type="HC3")
    ci = result.conf_int().loc["gcs_z"]
    return {"n": len(x), "events": int(x[outcome].sum()), "or": float(np.exp(result.params.gcs_z)),
            "low": float(np.exp(ci.iloc[0])), "high": float(np.exp(ci.iloc[1])), "p": float(result.pvalues.gcs_z)}

def interaction_fit(frame, outcome):
    x = frame[[outcome, "age", "male", "gcs_first", "database", "site"]].dropna().copy()
    x["age_z"] = x.groupby("database").age.transform(z)
    x["gcs_z"] = x.groupby("database").gcs_first.transform(z)
    x["eicu"] = x.database.eq("eICU").astype(int)
    x["gcs_eicu"] = x.gcs_z * x.eicu
    terms = ["gcs_z", "age_z", "male", "eicu", "gcs_eicu"]
    result = sm.GLM(x[outcome].astype(int), sm.add_constant(x[terms], has_constant="add"),
                    family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": x.site})
    return {"interaction_p": float(result.pvalues.gcs_eicu),
            "interaction_or": float(np.exp(result.params.gcs_eicu))}

m = pd.read_csv(ROOT / "analytic_cohort_dynamic_trajectories.csv")
m = m[m.incident_abd_risk.eq(1)].copy()
m["database"] = "MIMIC-IV"; m["site"] = "MIMIC-IV"
# First charted total GCS (gcs_admission is the lowest first-24h total). Run make_first_gcs.py first.
m = m.merge(pd.read_csv(ROOT / "mimic_first_gcs.csv")[["stay_id", "gcs_first"]], on="stay_id", how="left", validate="one_to_one")
m = m[["subject_id", "age", "male", "database", "site", "gcs_first", "late_abd", "late_delirium", "late_coma"]]

e = pd.read_csv(ROOT / "eicu_spine_outcome_feasibility_cohort.csv")
e = e[e.early_abd.eq(0) & e.late_outcome_observed.eq(1)].copy()
e["age"] = pd.to_numeric(e.age.replace({"> 89": "90"}), errors="coerce")
e["male"] = e.gender.eq("Male").astype(int); e["database"] = "eICU"; e["site"] = "eICU-" + e.hospitalid.astype(str)
e["gcs_first"] = e.gcs_first_24h
e = e.rename(columns={"patientunitstayid": "subject_id"})
e = e[["subject_id", "age", "male", "database", "site", "gcs_first", "late_abd", "late_delirium", "late_coma"]]

combined = pd.concat([m, e], ignore_index=True)
for c in ["late_abd", "late_delirium", "late_coma"]:
    combined[c] = pd.to_numeric(combined[c], errors="coerce").fillna(0).astype(int)

results = {}
for outcome in ["late_delirium", "late_coma", "late_abd"]:
    for db in ["MIMIC-IV", "eICU"]:
        results[f"{outcome}__{db}"] = fit(combined[combined.database.eq(db)], outcome)
    results[f"{outcome}__pooled"] = fit(combined, outcome, cluster="site")
    results[f"{outcome}__interaction"] = interaction_fit(combined, outcome)

combined.to_csv(ROOT / "two_database_delirium_coma_cohort.csv", index=False)
(ROOT / "two_database_delirium_coma_results.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
