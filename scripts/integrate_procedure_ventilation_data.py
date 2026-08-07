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
import statsmodels.api as sm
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
RNG = np.random.default_rng(SEED)
N_BOOT = 1000


def read_filtered(path, key, values, chunksize=300_000, **kwargs):
    frames = []
    total = 0
    for chunk in pd.read_csv(path, chunksize=chunksize, **kwargs):
        total += len(chunk)
        frames.append(chunk[chunk[key].isin(values)])
    return pd.concat(frames, ignore_index=True), total


full = pd.read_csv(ROOT / "analytic_cohort_with_emar_opioids.csv")
dynamic = pd.read_csv(ROOT / "analytic_cohort_dynamic_trajectories.csv")
full["intime"] = pd.to_datetime(full.intime)
cohort_hadm = set(full.hadm_id)
cohort_stay = set(full.stay_id)

procedures, procedures_total = read_filtered(
    SOURCE / "procedures_icd.csv.gz", "hadm_id", cohort_hadm, dtype={"icd_code": str}
)
dictionary = pd.read_csv(SOURCE / "d_icd_procedures.csv.gz", dtype={"icd_code": str})
procedures = procedures.merge(dictionary, on=["icd_code", "icd_version"], how="left", validate="many_to_one")
procedures["chartdate"] = pd.to_datetime(procedures.chartdate)
procedures = procedures.merge(full[["hadm_id", "intime"]], on="hadm_id", how="left", validate="many_to_one")
procedures["day_from_icu"] = (procedures.chartdate.dt.normalize() - procedures.intime.dt.normalize()).dt.days

title = procedures.long_title.fillna("")
spine_pattern = r"spin|vertebr|cervic|thorac|lumbar|lumbosacral|intervertebral"
procedures["spine_code"] = title.str.contains(spine_pattern, case=False, regex=True)
spine = procedures[procedures.spine_code].copy()
spine_title = spine.long_title.fillna("")
spine["fusion"] = spine_title.str.contains(r"fusion|refusion", case=False, regex=True)
spine["cervical"] = spine_title.str.contains(r"cervic", case=False, regex=True)
spine["thoracic"] = spine_title.str.contains(r"thorac", case=False, regex=True)
spine["lumbar"] = spine_title.str.contains(r"lumbar|lumbosacral", case=False, regex=True)
spine["decompression"] = spine_title.str.contains(r"release|decompress|laminect|excision.*disc", case=False, regex=True)
spine["instrumentation"] = spine_title.str.contains(r"internal fixation|interbody fusion device|instrument", case=False, regex=True)
spine["multilevel"] = spine_title.str.contains(r"2 or more|2 to 7|multiple", case=False, regex=True)

procedure_features = spine.groupby(["subject_id", "hadm_id"]).agg(
    spine_procedure_any=("spine_code", "max"),
    spine_code_n=("spine_code", "size"),
    first_spine_day_from_icu=("day_from_icu", "min"),
    last_spine_day_from_icu=("day_from_icu", "max"),
    fusion_any=("fusion", "max"), cervical_any=("cervical", "max"),
    thoracic_any=("thoracic", "max"), lumbar_any=("lumbar", "max"),
    decompression_any=("decompression", "max"), instrumentation_any=("instrumentation", "max"),
    multilevel_any=("multilevel", "max"),
).reset_index()
preicu = spine[spine.day_from_icu <= 0].groupby("hadm_id").size().rename("spine_code_preicu_n").reset_index()
near = spine[spine.day_from_icu.between(-1, 1)].groupby("hadm_id").size().rename("spine_code_near_icu_n").reset_index()
procedure_features = procedure_features.merge(preicu, on="hadm_id", how="left").merge(near, on="hadm_id", how="left")
procedure_features[["spine_code_preicu_n", "spine_code_near_icu_n"]] = procedure_features[["spine_code_preicu_n", "spine_code_near_icu_n"]].fillna(0)

procedure_events, procedure_events_total = read_filtered(
    SOURCE / "procedureevents.csv.gz", "stay_id", cohort_stay
)
items = pd.read_csv(SOURCE / "d_items.csv.gz")
procedure_events = procedure_events.merge(items[["itemid", "label", "category"]], on="itemid", how="left", validate="many_to_one")
procedure_events["starttime"] = pd.to_datetime(procedure_events.starttime)
procedure_events["endtime"] = pd.to_datetime(procedure_events.endtime)
procedure_events = procedure_events.merge(full[["stay_id", "intime"]], on="stay_id", how="left", validate="many_to_one")
procedure_events["hours_from_icu"] = (procedure_events.starttime - procedure_events.intime).dt.total_seconds() / 3600
early_events = procedure_events[procedure_events.hours_from_icu.between(0, 24, inclusive="left")].copy()

def union_minutes(group, label):
    intervals = []
    for row in group[group.label == label].itertuples():
        lo = max(row.starttime, row.intime)
        hi = min(row.endtime, row.intime + pd.Timedelta(hours=24))
        if pd.notna(lo) and pd.notna(hi) and hi > lo:
            intervals.append((lo, hi))
    if not intervals:
        return 0.0
    intervals.sort()
    merged = [list(intervals[0])]
    for lo, hi in intervals[1:]:
        if lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return sum((hi - lo).total_seconds() for lo, hi in merged) / 60

vent_rows = []
for (subject_id, hadm_id, stay_id), group in early_events.groupby(["subject_id", "hadm_id", "stay_id"]):
    labels = set(group.label.dropna())
    vent_rows.append({
        "subject_id": subject_id, "hadm_id": hadm_id, "stay_id": stay_id,
        "invasive_vent_any_24h": int("Invasive Ventilation" in labels),
        "invasive_vent_minutes_24h": union_minutes(group, "Invasive Ventilation"),
        "intubation_any_24h": int("Intubation" in labels),
        "extubation_any_24h": int(bool(labels & {"Extubation", "Unplanned Extubation (patient-initiated)", "Unplanned Extubation (non-patient initiated)"})),
    })
vent_features = pd.DataFrame(vent_rows)

services, services_total = read_filtered(SOURCE / "services.csv.gz", "hadm_id", cohort_hadm)
services["transfertime"] = pd.to_datetime(services.transfertime)
services = services.merge(full[["hadm_id", "intime"]], on="hadm_id", how="left", validate="many_to_one")
service_pre = services[services.transfertime <= services.intime].sort_values("transfertime").groupby("hadm_id").tail(1)
first_service = services.sort_values("transfertime").groupby("hadm_id").head(1)
service_selected = first_service[["hadm_id", "curr_service"]].merge(
    service_pre[["hadm_id", "curr_service"]].rename(columns={"curr_service": "pre_service"}), on="hadm_id", how="left"
)
service_selected["index_service"] = service_selected.pre_service.fillna(service_selected.curr_service)
service_selected["neurosurgery_service"] = (service_selected.index_service == "NSURG").astype(int)
service_selected["orthopedic_service"] = (service_selected.index_service == "ORTHO").astype(int)

transfers, transfers_total = read_filtered(SOURCE / "transfers.csv.gz", "hadm_id", cohort_hadm)
transfers["intime_transfer"] = pd.to_datetime(transfers.intime)
transfers["outtime_transfer"] = pd.to_datetime(transfers.outtime)
transfers = transfers.drop(columns=["intime", "outtime"])
transfers = transfers.merge(full[["hadm_id", "intime"]], on="hadm_id", how="left", validate="many_to_one")
prior = transfers[transfers.outtime_transfer <= transfers.intime].sort_values("outtime_transfer").groupby("hadm_id").tail(1)
prior_features = prior[["hadm_id", "careunit"]].rename(columns={"careunit": "pre_icu_careunit"})
prior_features["pacu_before_icu"] = (prior_features.pre_icu_careunit == "PACU").astype(int)

enhanced = full.merge(procedure_features, on=["subject_id", "hadm_id"], how="left")
enhanced = enhanced.merge(vent_features, on=["subject_id", "hadm_id", "stay_id"], how="left")
enhanced = enhanced.merge(service_selected[["hadm_id", "index_service", "neurosurgery_service", "orthopedic_service"]], on="hadm_id", how="left")
enhanced = enhanced.merge(prior_features, on="hadm_id", how="left")
binary = ["spine_procedure_any", "fusion_any", "cervical_any", "thoracic_any", "lumbar_any", "decompression_any", "instrumentation_any", "multilevel_any", "invasive_vent_any_24h", "intubation_any_24h", "extubation_any_24h", "neurosurgery_service", "orthopedic_service", "pacu_before_icu"]
counts = ["spine_code_n", "spine_code_preicu_n", "spine_code_near_icu_n", "invasive_vent_minutes_24h"]
enhanced[binary + counts] = enhanced[binary + counts].fillna(0)
enhanced["procedure_confirmed"] = enhanced.spine_procedure_any.astype(int)
enhanced["procedure_preicu_confirmed"] = (enhanced.spine_code_preicu_n > 0).astype(int)
enhanced["log_spine_code_n"] = np.log1p(enhanced.spine_code_n)
enhanced["log_vent_minutes_24h"] = np.log1p(enhanced.invasive_vent_minutes_24h)


def zscore(series):
    return (series - series.mean()) / series.std(ddof=0)

def association_model(frame, name):
    columns = ["late_abd", "pain_mean", "mh_any", "age", "male", "elixhauser_score", "gcs_admission", "other_neurological", "direct_icu_admission", "fusion_any", "cervical_any", "log_spine_code_n", "invasive_vent_any_24h"]
    x = frame.loc[frame.incident_abd_risk == 1, columns].dropna().copy()
    for column in ["pain_mean", "age", "elixhauser_score", "gcs_admission", "log_spine_code_n"]:
        x[column + "_z"] = zscore(x[column])
    predictors = ["pain_mean_z", "mh_any", "age_z", "male", "elixhauser_score_z", "gcs_admission_z", "other_neurological", "direct_icu_admission", "fusion_any", "cervical_any", "log_spine_code_n_z", "invasive_vent_any_24h"]
    x[predictors] = x[predictors].astype(float)
    model = sm.GLM(x.late_abd, sm.add_constant(x[predictors], has_constant="add"), family=sm.families.Binomial()).fit(cov_type="HC3")
    ci = model.conf_int()
    return pd.DataFrame([{ "model": name, "n": len(x), "events": int(x.late_abd.sum()), "term": term,
        "or": float(np.exp(model.params[term])), "ci_low": float(np.exp(ci.loc[term, 0])), "ci_high": float(np.exp(ci.loc[term, 1])), "p": float(model.pvalues[term])} for term in predictors])

association_results = pd.concat([
    association_model(enhanced, "original_cohort_procedure_adjusted"),
    association_model(enhanced[enhanced.procedure_confirmed == 1], "procedure_confirmed_cohort"),
    association_model(enhanced[enhanced.procedure_preicu_confirmed == 1], "preicu_procedure_confirmed_cohort"),
], ignore_index=True)


def prediction_pipeline(columns):
    prep = ColumnTransformer([("numeric", Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ]), columns)])
    return Pipeline([("prepare", prep), ("model", LogisticRegression(C=0.1, penalty="l2", solver="liblinear", max_iter=2000))])

def cv_metrics(frame, columns):
    frame = frame.reset_index(drop=True)
    X = frame[columns]; y = frame.late_abd.astype(int).to_numpy()
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=SEED)
    total = np.zeros(len(frame)); count = np.zeros(len(frame)); base = prediction_pipeline(columns)
    for train, test in splitter.split(X, y):
        model = clone(base); model.fit(X.iloc[train], y[train]); total[test] += model.predict_proba(X.iloc[test])[:, 1]; count[test] += 1
    p = total / count
    point = {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)), "brier": float(brier_score_loss(y, p))}
    boot = {k: [] for k in point}
    for _ in range(N_BOOT):
        idx = RNG.integers(0, len(y), len(y))
        if np.unique(y[idx]).size < 2: continue
        boot["auroc"].append(roc_auc_score(y[idx], p[idx])); boot["auprc"].append(average_precision_score(y[idx], p[idx])); boot["brier"].append(brier_score_loss(y[idx], p[idx]))
    return {"n": len(y), "events": int(y.sum()), **point, "intervals": {k: [float(v) for v in np.percentile(x, [2.5, 97.5])] for k, x in boot.items()}}

dynamic_enhanced = dynamic.merge(enhanced[["subject_id", "stay_id", "procedure_confirmed", "procedure_preicu_confirmed", "fusion_any", "cervical_any", "log_spine_code_n", "invasive_vent_any_24h", "log_vent_minutes_24h", "neurosurgery_service", "orthopedic_service", "pacu_before_icu"]], on=["subject_id", "stay_id"], how="left", validate="one_to_one")
base_columns = ["age", "male", "elixhauser_score", "gcs_admission", "other_neurological", "direct_icu_admission", "mh_any"]
full_columns = base_columns + ["pain_mean", "log_mme", "pain_slope_12h", "log_mme_change_12h", "sedative_event_n_24h", "rass_slope_12h", "gcs_slope_12h"]
procedure_columns = base_columns + ["fusion_any", "cervical_any", "log_spine_code_n", "invasive_vent_any_24h"]
full_procedure_columns = full_columns + ["fusion_any", "cervical_any", "log_spine_code_n", "invasive_vent_any_24h"]

prediction_results = {}
for cohort_name, frame in [
    ("original", dynamic_enhanced),
    ("procedure_confirmed", dynamic_enhanced[dynamic_enhanced.procedure_confirmed == 1]),
    ("preicu_procedure_confirmed", dynamic_enhanced[dynamic_enhanced.procedure_preicu_confirmed == 1]),
]:
    for model_name, columns in [("baseline", base_columns), ("procedure_adjusted", procedure_columns), ("full_dynamic", full_columns), ("full_dynamic_procedure_adjusted", full_procedure_columns)]:
        prediction_results[f"{cohort_name}__{model_name}"] = cv_metrics(frame, columns)

quality = {
    "source_rows": {"procedureevents": procedure_events_total, "procedures_icd": procedures_total, "services": services_total, "transfers": transfers_total},
    "matched_rows": {"procedureevents": len(procedure_events), "procedures_icd": len(procedures), "services": len(services), "transfers": len(transfers)},
    "coverage": {
        "procedureevents_stays": int(procedure_events.stay_id.nunique()),
        "procedures_icd_admissions": int(procedures.hadm_id.nunique()),
        "services_admissions": int(services.hadm_id.nunique()),
        "transfers_admissions": int(transfers.hadm_id.nunique()),
        "procedure_confirmed_admissions": int(enhanced.procedure_confirmed.sum()),
        "preicu_procedure_confirmed_admissions": int(enhanced.procedure_preicu_confirmed.sum()),
        "near_icu_procedure_confirmed_admissions": int((enhanced.spine_code_near_icu_n > 0).sum()),
        "invasive_ventilation_first24": int(enhanced.invasive_vent_any_24h.sum()),
    },
    "dictionary_match": {"icd_procedure_titles": float(procedures.long_title.notna().mean()), "procedureevent_labels": float(procedure_events.label.notna().mean())},
    "hcpcs_cohort_rows": 0,
    "version_provenance": "Downloaded after MIMIC-IV v3.1 BigQuery/PhysioNet access; CSV files contain no embedded version metadata. Do not claim v3.0 provenance without checksum or download-page confirmation.",
}

enhanced.to_csv(ROOT / "analytic_cohort_procedure_enhanced.csv", index=False)
association_results.to_csv(ROOT / "procedure_adjusted_association_results.csv", index=False)
(ROOT / "procedure_ventilation_results.json").write_text(json.dumps({"quality": quality, "prediction": prediction_results}, indent=2))
print(json.dumps(quality, indent=2))
print("\nASSOCIATIONS")
print(association_results[association_results.term.isin(["pain_mean_z", "mh_any", "fusion_any", "cervical_any", "invasive_vent_any_24h"])].to_string(index=False))
print("\nPREDICTION")
print(pd.DataFrame(prediction_results).T[["n", "events", "auroc", "auprc", "brier"]].to_string())
