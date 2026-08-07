from pathlib import Path
import os
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ["MIMIC_DATA_DIR"])
sys.path.insert(0, str(ROOT / ".python_deps"))

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

SEED = 20260803
RNG = np.random.default_rng(SEED)

FILES = ["discharge.csv.gz", "discharge_detail.csv.gz", "radiology.csv.gz", "radiology_detail.csv.gz"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def filtered_notes(filename, hadm_ids, chunksize=20_000):
    hits, total = [], 0
    for chunk in pd.read_csv(SOURCE / filename, chunksize=chunksize):
        total += len(chunk)
        hit = chunk[chunk.hadm_id.isin(hadm_ids)]
        if not hit.empty:
            hits.append(hit)
    return pd.concat(hits, ignore_index=True), total


def any_pattern(text, patterns):
    return text.str.contains("|".join(f"(?:{p})" for p in patterns), case=False, regex=True, na=False)


def agreement(a, b):
    a, b = a.astype(int), b.astype(int)
    tab = pd.crosstab(a, b).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    tn, fp, fn, tp = tab.loc[0, 0], tab.loc[0, 1], tab.loc[1, 0], tab.loc[1, 1]
    return {
        "n": int(len(a)), "agreement": float((a == b).mean()), "kappa": float(cohen_kappa_score(a, b)),
        "structured_positive": int(a.sum()), "note_positive": int(b.sum()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "sensitivity_vs_structured": float(tp / (tp + fn)) if tp + fn else None,
        "specificity_vs_structured": float(tn / (tn + fp)) if tn + fp else None,
        "ppv_vs_structured": float(tp / (tp + fp)) if tp + fp else None,
        "npv_vs_structured": float(tn / (tn + fn)) if tn + fn else None,
    }


cohort = pd.read_csv(ROOT / "analytic_cohort_supplemental_context.csv")
cohort["intime"] = pd.to_datetime(cohort.intime)
cohort["outtime"] = pd.to_datetime(cohort.outtime)
cohort["dischtime"] = pd.to_datetime(cohort.dischtime)
hadm_ids = set(cohort.hadm_id)

discharge, discharge_total = filtered_notes("discharge.csv.gz", hadm_ids)
radiology, radiology_total = filtered_notes("radiology.csv.gz", hadm_ids)
for df in [discharge, radiology]:
    df["charttime"] = pd.to_datetime(df.charttime)
    df["storetime"] = pd.to_datetime(df.storetime)

# Retain the latest discharge summary per admission to avoid duplicated drafts/addenda.
discharge = discharge.sort_values(["hadm_id", "charttime", "storetime", "note_seq"]).groupby("hadm_id").tail(1)
discharge["text_norm"] = discharge.text.fillna("").str.replace(r"\s+", " ", regex=True)
radiology["text_norm"] = radiology.text.fillna("").str.replace(r"\s+", " ", regex=True)

spine_patterns = [
    r"\bspine surgery\b", r"\bspinal surgery\b", r"\bspinal fusion\b", r"\bvertebral fusion\b",
    r"\blaminectom(?:y|ies)\b", r"\blaminoplast(?:y|ies)\b", r"\bdiscectom(?:y|ies)\b",
    r"\bcorpectom(?:y|ies)\b", r"\bforaminotom(?:y|ies)\b", r"\bACDF\b", r"\bTLIF\b", r"\bPLIF\b",
    r"\bposterior cervical fusion\b", r"\blumbar fusion\b", r"\bthoracic fusion\b",
]
delirium_specific = [r"\bdelirium\b", r"\bdelirious\b", r"\btoxic metabolic encephalopathy\b", r"\bacute encephalopathy\b"]
confusion_broad = [r"\baltered mental status\b", r"\bconfus(?:ed|ion)\b", r"\bdisorient(?:ed|ation)\b"]
sedation = [r"\bsedat(?:ed|ion)\b", r"\bintubat(?:ed|ion)\b", r"\bmechanical ventilation\b", r"\bpropofol\b"]
psychiatric = [r"\bdepression\b", r"\bmajor depressive\b", r"\bbipolar\b", r"\bschizophren", r"\bpsychosis\b", r"\bPTSD\b"]
substance = [r"\balcohol (?:abuse|dependence|use disorder)\b", r"\bsubstance (?:abuse|dependence|use disorder)\b", r"\bopioid use disorder\b", r"\bdrug abuse\b"]
chronic_opioid = [r"\bchronic opioid", r"\bopioid tolerant\b", r"\blong[- ]term (?:opioid|oxycodone|hydrocodone|morphine|fentanyl|methadone)"]

discharge["note_spine_procedure"] = any_pattern(discharge.text_norm, spine_patterns)
discharge["note_delirium_specific"] = any_pattern(discharge.text_norm, delirium_specific)
discharge["note_confusion_broad"] = discharge.note_delirium_specific | any_pattern(discharge.text_norm, confusion_broad)
discharge["note_sedation_or_intubation"] = any_pattern(discharge.text_norm, sedation)
discharge["note_psychiatric"] = any_pattern(discharge.text_norm, psychiatric)
discharge["note_substance"] = any_pattern(discharge.text_norm, substance)
discharge["note_chronic_opioid"] = any_pattern(discharge.text_norm, chronic_opioid)

radiology["rad_spine_procedure"] = any_pattern(radiology.text_norm, spine_patterns + [r"\bspinal hardware\b", r"\bfusion hardware\b"])
rad_features = radiology.groupby("hadm_id").agg(
    radiology_note_n=("note_id", "size"),
    radiology_spine_procedure=("rad_spine_procedure", "max"),
    radiology_first_time=("charttime", "min"),
    radiology_last_time=("charttime", "max"),
).reset_index()

note_cols = ["hadm_id", "note_id", "charttime", "storetime", "note_spine_procedure", "note_delirium_specific",
             "note_confusion_broad", "note_sedation_or_intubation", "note_psychiatric", "note_substance", "note_chronic_opioid"]
features = cohort.merge(discharge[note_cols], on="hadm_id", how="left", validate="one_to_one")
features = features.merge(rad_features, on="hadm_id", how="left", validate="one_to_one")
binary = ["note_spine_procedure", "note_delirium_specific", "note_confusion_broad", "note_sedation_or_intubation",
          "note_psychiatric", "note_substance", "note_chronic_opioid", "radiology_spine_procedure"]
features[binary] = features[binary].fillna(False).astype(int)
features["note_or_radiology_spine"] = features[["note_spine_procedure", "radiology_spine_procedure"]].max(axis=1)

# Notes are post-hospitalization validation evidence only. No note-derived variable is used in prediction.
features.to_csv(ROOT / "analytic_cohort_note_validation.csv", index=False)

incident = features[features.incident_abd_risk.eq(1)].copy()
with_notes = incident[incident.note_id.notna()].copy()

# Blinded-style human adjudication roster: all note-available positives + 100 note-available negatives.
# Outcome/exposure/model columns are intentionally absent. Review IDs are randomized.
positive_ids = with_notes.loc[with_notes.late_abd.eq(1), "hadm_id"].tolist()
negative_ids = with_notes.loc[with_notes.late_abd.eq(0), "hadm_id"].tolist()
sampled_negative = RNG.choice(negative_ids, size=min(100, len(negative_ids)), replace=False).tolist()
review_hadm = positive_ids + sampled_negative
RNG.shuffle(review_hadm)
review = discharge[discharge.hadm_id.isin(review_hadm)][["hadm_id", "note_id", "charttime"]].copy()
review = review.set_index("hadm_id").reindex(review_hadm).reset_index()
review.insert(0, "review_id", [f"NV-{i:03d}" for i in range(1, len(review) + 1)])
review["spine_surgery_confirmed"] = ""
review["procedure_region"] = ""
review["delirium_or_acute_confusion_documented"] = ""
review["deep_sedation_or_intubation_documented"] = ""
review["psychiatric_history_documented"] = ""
review["chronic_preoperative_opioid_documented"] = ""
review["reviewer_confidence"] = ""
review["adjudication_notes"] = ""
review.to_csv(ROOT / "note_validation_blinded_review_form.csv", index=False)
review_packet = review[["review_id", "note_id", "charttime"]].merge(
    discharge[["note_id", "text"]], on="note_id", how="left", validate="one_to_one")
review_packet[["review_id", "charttime", "text"]].to_csv(
    ROOT / "note_validation_blinded_review_packet.csv.gz", index=False, compression="gzip")

results = {
    "source_rows": {"discharge": discharge_total, "radiology": radiology_total},
    "cohort": {"n": len(cohort), "discharge_coverage": int(features.note_id.notna().sum()),
               "radiology_coverage": int(features.radiology_note_n.notna().sum()),
               "incident_n": len(incident), "incident_events": int(incident.late_abd.sum()),
               "incident_discharge_coverage": int(incident.note_id.notna().sum())},
    "procedure_validation": {
        "discharge_spine_mentions": int(features.note_spine_procedure.sum()),
        "radiology_spine_mentions": int(features.radiology_spine_procedure.sum()),
        "either_note_source": int(features.note_or_radiology_spine.sum()),
        "agreement_with_icd_procedure": agreement(features.procedure_confirmed, features.note_or_radiology_spine),
    },
    "outcome_validation_incident_with_discharge": {
        "specific_delirium_vs_structured_delirium": agreement(with_notes.late_delirium, with_notes.note_delirium_specific),
        "broad_confusion_vs_structured_delirium": agreement(with_notes.late_delirium, with_notes.note_confusion_broad),
        "broad_confusion_vs_composite_abd": agreement(with_notes.late_abd, with_notes.note_confusion_broad),
        "note_sedation_or_intubation_n": int(with_notes.note_sedation_or_intubation.sum()),
        "structured_event_with_sedation_or_intubation_n": int(with_notes.loc[with_notes.late_abd.eq(1), "note_sedation_or_intubation"].sum()),
        "structured_coma_with_sedation_or_intubation_n": int(with_notes.loc[with_notes.late_coma.eq(1), "note_sedation_or_intubation"].sum()),
    },
    "context_mentions": {"psychiatric": int(features.note_psychiatric.sum()), "substance": int(features.note_substance.sum()),
                         "chronic_opioid": int(features.note_chronic_opioid.sum())},
    "review_roster": {"intended_n": len(review_hadm), "rows_with_discharge_note": int(review.note_id.notna().sum()),
                      "all_structured_positive_n": len(positive_ids), "sampled_structured_negative_n": len(sampled_negative),
                      "blinding": "Outcome, pain, opioid, and model variables omitted from review form."},
    "interpretation": "Automated text mentions are screening evidence, not human adjudication. Discharge notes are post-outcome and were not used as model predictors.",
}
(ROOT / "note_validation_results.json").write_text(json.dumps(results, indent=2))
(ROOT / "note_validation_source_checksums.sha256").write_text("\n".join(f"{sha256(SOURCE / f)}  {f}" for f in FILES) + "\n")
print(json.dumps(results, indent=2))
