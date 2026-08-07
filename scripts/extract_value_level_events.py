from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
COHORT_PATH = HERE.parent / "spine_cohort.csv"

cohort = pd.read_csv(COHORT_PATH)
cohort["intime"] = pd.to_datetime(cohort["intime"], errors="coerce")
cohort["outtime"] = pd.to_datetime(cohort["outtime"], errors="coerce")
cohort = cohort.sort_values(["subject_id", "intime"]).drop_duplicates("subject_id")
cohort["day7_end"] = cohort["intime"] + pd.Timedelta(days=7)
cohort["window_end"] = cohort[["outtime", "day7_end"]].min(axis=1)
stays = set(cohort.stay_id.dropna().astype(int))

items = pd.read_csv(RAW / "d_items.csv.gz", usecols=["itemid", "label", "category", "unitname"])
labels = items.set_index("itemid")["label"].to_dict()

pain_ids = {223791, 224409, 227881, 229702}
delirium_ids = set(items.loc[items.label.fillna("").str.contains(r"CAM.?ICU|Delirium assessment", case=False, regex=True), "itemid"].astype(int))
# Actual observed sedation scale only; exclude goal RASS and CAM component surrogates.
rass_ids = set(items.loc[items.label.fillna("").str.fullmatch(r"Richmond-RAS Scale", case=False), "itemid"].astype(int))
gcs_ids = {220739, 223900, 223901}
wanted = pain_ids | delirium_ids | rass_ids | gcs_ids

kept = []
cols = ["subject_id", "hadm_id", "stay_id", "charttime", "itemid", "value", "valuenum", "valueuom"]
for chunk in pd.read_csv(RAW / "chartevents.csv.gz", usecols=cols, chunksize=1_000_000, low_memory=False):
    chunk = chunk[chunk.stay_id.isin(stays) & chunk.itemid.isin(wanted)]
    if chunk.empty:
        continue
    chunk["charttime"] = pd.to_datetime(chunk["charttime"], errors="coerce")
    chunk = chunk.merge(cohort[["stay_id", "intime", "window_end"]], on="stay_id", how="inner", validate="many_to_one")
    chunk = chunk[(chunk.charttime >= chunk.intime) & (chunk.charttime <= chunk.window_end)]
    if not chunk.empty:
        kept.append(chunk[cols])

events = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=cols)
events["label"] = events.itemid.map(labels)
events["hours_from_icu"] = (events.charttime - events.stay_id.map(cohort.set_index("stay_id").intime)) / pd.Timedelta(hours=1)
events["domain"] = ""
events.loc[events.itemid.isin(pain_ids), "domain"] = "pain"
events.loc[events.itemid.isin(delirium_ids), "domain"] = "delirium"
events.loc[events.itemid.isin(rass_ids), "domain"] = "rass"
events.loc[events.itemid.isin(gcs_ids), "domain"] = "gcs"
events.to_csv(HERE / "value_level_chartevents_7d.csv.gz", index=False, compression="gzip")

print({
    "rows": len(events),
    "patients": int(events.subject_id.nunique()),
    "by_domain": events.groupby("domain").agg(rows=("itemid", "size"), patients=("subject_id", "nunique")).to_dict("index"),
})
