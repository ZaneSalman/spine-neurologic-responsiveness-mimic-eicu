"""First and lowest total GCS in ICU hours 0-24 for MIMIC-IV stays.

A total is formed only when the eye, verbal and motor components are charted at
the same time. `gcs_first` is the earliest such total; `gcs_min` is the lowest.
Writes mimic_first_gcs.csv, which is patient level and must not be committed.
"""
from pathlib import Path
import sys

import pandas as pd

GCS_ITEMS = [220739, 223900, 223901]  # eye, verbal, motor


def first_and_lowest_gcs(events):
    v = events[events.itemid.isin(GCS_ITEMS) & (events.hours_from_icu >= 0) & (events.hours_from_icu < 24)]
    t = v.pivot_table(index=["stay_id", "charttime"], columns="itemid", values="valuenum", aggfunc="first").dropna()
    t = t.sum(axis=1).rename("gcs").reset_index().sort_values(["stay_id", "charttime"])
    return t.groupby("stay_id").gcs.agg(gcs_first="first", gcs_min="min", gcs_last="last").reset_index()


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent)
    events = pd.read_csv(root / "value_level_chartevents_7d.csv.gz", low_memory=False)
    out = first_and_lowest_gcs(events)
    out.to_csv(root / "mimic_first_gcs.csv", index=False)
    print(f"stays with a total GCS in hours 0-24: {len(out)}")
