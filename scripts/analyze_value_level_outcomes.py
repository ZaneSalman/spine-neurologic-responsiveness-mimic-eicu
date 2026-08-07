import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / ".python_deps"))

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, fisher_exact, chi2_contingency
import statsmodels.api as sm

cohort = pd.read_csv(HERE.parent / "spine_cohort.csv")
cohort["intime"] = pd.to_datetime(cohort.intime, errors="coerce")
cohort["outtime"] = pd.to_datetime(cohort.outtime, errors="coerce")
cohort = cohort.sort_values(["subject_id", "intime"]).drop_duplicates("subject_id")
cohort["mh_any"] = cohort[["depression", "psychoses", "alcohol_abuse", "drug_abuse"]].fillna(0).max(axis=1).astype(int)
cohort["male"] = (cohort.gender == "M").astype(int)

events = pd.read_csv(HERE / "value_level_chartevents_7d.csv.gz")
pain = events[(events.domain == "pain") & (events.hours_from_icu >= 0) & (events.hours_from_icu < 24) & events.valuenum.between(0, 10)].copy()
pain_summary = pain.groupby("stay_id").valuenum.agg(pain_n="size", pain_mean="mean", pain_sd="std", pain_max="max", pain_min="min")
pain_summary["pain_range"] = pain_summary.pain_max - pain_summary.pain_min

direct_delirium = events[(events.label == "Delirium assessment") & (events.value == "Positive")]
coma = events[(events.domain == "rass") & (events.valuenum <= -4)]

def stays_between(frame, lo, hi=168):
    return set(frame[(frame.hours_from_icu >= lo) & (frame.hours_from_icu <= hi)].stay_id.astype(int))

early_delirium = stays_between(direct_delirium, 0, 24)
late_delirium = stays_between(direct_delirium, 24, 168)
early_coma = stays_between(coma, 0, 24)
late_coma = stays_between(coma, 24, 168)
early_abd = early_delirium | early_coma
late_abd = late_delirium | late_coma

df = cohort.merge(pain_summary, on="stay_id", how="left", validate="one_to_one")
df["early_abd"] = df.stay_id.isin(early_abd).astype(int)
df["late_abd"] = df.stay_id.isin(late_abd).astype(int)
df["early_delirium"] = df.stay_id.isin(early_delirium).astype(int)
df["late_delirium"] = df.stay_id.isin(late_delirium).astype(int)
df["early_coma"] = df.stay_id.isin(early_coma).astype(int)
df["late_coma"] = df.stay_id.isin(late_coma).astype(int)
df["incident_abd_risk"] = (df.early_abd == 0).astype(int)
df["incident_delirium_risk"] = (df.early_delirium == 0).astype(int)
df["incident_coma_risk"] = (df.early_coma == 0).astype(int)

def med_iqr(x):
    x = pd.Series(x).dropna()
    return {"n": int(len(x)), "median": float(x.median()), "q1": float(x.quantile(.25)), "q3": float(x.quantile(.75))}

desc = {
    "cohort_n": int(len(df)),
    "mh_any_n": int(df.mh_any.sum()),
    "early_abd_n": int(df.early_abd.sum()),
    "late_abd_n": int(df.late_abd.sum()),
    "incident_abd_risk_n": int(df.incident_abd_risk.sum()),
    "incident_abd_events_n": int(df.loc[df.incident_abd_risk == 1, "late_abd"].sum()),
    "pain_complete_n": int(df.pain_mean.notna().sum()),
    "pain_two_plus_n": int((df.pain_n >= 2).sum()),
    "pain_mean": med_iqr(df.pain_mean),
    "pain_sd": med_iqr(df.pain_sd),
}

tests = []
for metric in ["pain_mean", "pain_sd", "pain_max", "pain_range", "pain_n"]:
    a = df.loc[df.mh_any == 0, metric].dropna(); b = df.loc[df.mh_any == 1, metric].dropna()
    stat, pv = mannwhitneyu(a, b, alternative="two-sided")
    tests.append({"comparison": "mh_any", "variable": metric, "group0": med_iqr(a), "group1": med_iqr(b), "test": "Mann-Whitney U", "statistic": float(stat), "p": float(pv)})
for outcome, risk in [("late_abd", "incident_abd_risk"), ("late_delirium", "incident_delirium_risk"), ("late_coma", "incident_coma_risk")]:
    x = df[df[risk] == 1]
    tab = pd.crosstab(x.mh_any, x[outcome]).reindex(index=[0,1], columns=[0,1], fill_value=0)
    odds, pv = fisher_exact(tab.values)
    tests.append({"comparison": "mh_any", "variable": outcome, "table": tab.values.tolist(), "test": "Fisher exact", "odds_ratio": float(odds), "p": float(pv)})

# Holm correction across the prespecified unadjusted comparisons.
order = np.argsort([t["p"] for t in tests])
adjusted = np.empty(len(tests))
running = 0
for rank, idx in enumerate(order):
    val = min(1.0, (len(tests)-rank) * tests[idx]["p"])
    running = max(running, val); adjusted[idx] = running
for t, p_adj in zip(tests, adjusted): t["p_holm"] = float(p_adj)

def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)

def fit_model(name, outcome, risk_col, pain_metric):
    cols = [outcome, risk_col, pain_metric, "mh_any", "age", "male", "elixhauser_score", "gcs_admission", "other_neurological", "direct_icu_admission"]
    x = df.loc[df[risk_col] == 1, cols].dropna().copy()
    for c in [pain_metric, "age", "elixhauser_score", "gcs_admission"]:
        x[c + "_z"] = zscore(x[c])
    predictors = [pain_metric + "_z", "mh_any", "age_z", "male", "elixhauser_score_z", "gcs_admission_z", "other_neurological", "direct_icu_admission"]
    X = sm.add_constant(x[predictors], has_constant="add")
    model = sm.GLM(x[outcome], X, family=sm.families.Binomial()).fit(cov_type="HC3")
    ci = model.conf_int()
    rows = []
    for term in predictors:
        rows.append({
            "model": name, "outcome": outcome, "risk_n": int(len(x)), "events": int(x[outcome].sum()),
            "term": term, "or": float(np.exp(model.params[term])),
            "ci_low": float(np.exp(ci.loc[term, 0])), "ci_high": float(np.exp(ci.loc[term, 1])),
            "p": float(model.pvalues[term]), "aic": float(model.aic),
        })
    return rows

models = []
models += fit_model("primary_mean_incident_abd", "late_abd", "incident_abd_risk", "pain_mean")
models += fit_model("variability_incident_abd", "late_abd", "incident_abd_risk", "pain_sd")
models += fit_model("sensitivity_mean_incident_delirium", "late_delirium", "incident_delirium_risk", "pain_mean")
models += fit_model("sensitivity_mean_incident_coma", "late_coma", "incident_coma_risk", "pain_mean")
models += fit_model("sensitivity_max_incident_abd", "late_abd", "incident_abd_risk", "pain_max")

pd.DataFrame(models).to_csv(HERE / "adjusted_model_results.csv", index=False)
df.to_csv(HERE / "analytic_cohort_value_level.csv", index=False)
(HERE / "descriptive_and_tests.json").write_text(json.dumps({"descriptive": desc, "unadjusted_tests": tests}, indent=2))

print(json.dumps(desc, indent=2))
print(pd.DataFrame(models).query("term in ['pain_mean_z','pain_sd_z','pain_max_z','mh_any']").to_string(index=False))
