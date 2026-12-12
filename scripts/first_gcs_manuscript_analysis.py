"""All GCS results reported in the manuscript and its supplement.

Exposure: first charted total GCS in ICU hours 0-24 (lowest GCS = sensitivity).

Usage:  python first_gcs_manuscript_analysis.py [ANALYSIS_FOLDER]

ANALYSIS_FOLDER holds the intermediate files made by the earlier stages and
defaults to this script's folder. Output is aggregate only: it is printed and
written to first_gcs_manuscript_results.json in the current directory.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_first_gcs import first_and_lowest_gcs  # noqa: E402

warnings.filterwarnings("ignore")
OUTCOMES = ["late_abd", "late_delirium", "late_coma"]


def flag(s):
    values = {"1": 1, "0": 0, "true": 1, "false": 0, "1.0": 1, "0.0": 0}
    return s.astype(str).str.strip().str.lower().map(values).fillna(0).astype(int)


def load(root):
    m = pd.read_csv(root / "analytic_cohort_dynamic_trajectories.csv")
    m = m[flag(m.incident_abd_risk).eq(1)].copy()
    events = pd.read_csv(root / "value_level_chartevents_7d.csv.gz", low_memory=False)
    m = m.merge(first_and_lowest_gcs(events), on="stay_id", how="left", validate="one_to_one")
    procedure = pd.read_csv(root / "analytic_cohort_procedure_enhanced.csv")[
        ["stay_id", "invasive_vent_any_24h", "pacu_before_icu", "procedure_confirmed", "procedure_preicu_confirmed"]]
    m = m.merge(procedure, on="stay_id", how="left", validate="one_to_one")
    m["sed"] = m.sedative_any_24h.fillna(0).gt(0).astype(int)
    m["vent"] = m.invasive_vent_any_24h.fillna(0).gt(0).astype(int)
    m["database"] = "MIMIC-IV"
    m["site"] = "MIMIC-IV"

    # Repeated coma: two RASS -4/-5 readings at least one hour apart, hours 24-168.
    deep = events[events.domain.eq("rass") & events.hours_from_icu.between(24, 168) & events.valuenum.isin([-4, -5])]
    span = deep.groupby("stay_id").hours_from_icu.agg(["size", "min", "max"])
    repeated = span.index[(span["size"] >= 2) & (span["max"] - span["min"] >= 1)]
    m["late_coma_repeated"] = m.stay_id.isin(repeated).astype(int)

    # Any sedation (RASS) or delirium assessment in hours 24-168.
    later = events[events.domain.isin(["rass", "delirium"]) & events.hours_from_icu.between(24, 168)]
    m["assessed_later"] = m.stay_id.isin(later.stay_id).astype(int)

    eligible = pd.read_csv(root / "eicu_spine_outcome_feasibility_cohort.csv")
    eligible["age"] = pd.to_numeric(eligible.age.replace({"> 89": "90"}), errors="coerce")
    eligible["male"] = eligible.gender.eq("Male").astype(int)
    e = eligible[flag(eligible.early_abd).eq(0) & flag(eligible.late_outcome_observed).eq(1)].copy()
    e["database"] = "eICU"
    e["site"] = "eICU-" + e.hospitalid.astype(str)
    c = pd.read_csv(root / "eicu_spine_nursechart_candidates.csv.gz", low_memory=False)
    total = ((c.nursingchartcelltypevallabel.eq("Glasgow coma score") & c.nursingchartcelltypevalname.eq("GCS Total"))
             | c.nursingchartcelltypevallabel.eq("Score (Glasgow Coma Scale)"))
    x = c[total & c.nursingchartoffset.between(0, 1439)].copy()
    x["v"] = pd.to_numeric(x.nursingchartvalue, errors="coerce")
    x = x[x.v.between(3, 15)].sort_values("nursingchartoffset")
    x = x.groupby("patientunitstayid").v.agg(gcs_first="first", gcs_min="min").reset_index()
    e = e.merge(x, on="patientunitstayid", how="left", validate="one_to_one")

    for frame in (m, e):
        for outcome in OUTCOMES:
            frame[outcome] = flag(frame[outcome])
    return m, e, eligible


def odds_ratio(frame, outcome, feature="gcs_first", adjust=True, covariates=(), product=None):
    """OR per within-database SD higher GCS. With `product`, return the interaction term."""
    cols = [outcome, "age", "male", feature, "database", "site", *covariates]
    x = frame[list(dict.fromkeys(cols + ([product] if product and product != "eicu" else [])))].dropna().copy()
    out = {"n": len(x), "events": int(x[outcome].sum())}
    if len(x) < 20 or out["events"] < 3:
        return out
    for v in (feature, "age"):
        x[v + "_z"] = x.groupby("database")[v].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    x["eicu"] = x.database.eq("eICU").astype(int)
    pooled = x.database.nunique() > 1
    terms = [feature + "_z"] + (["age_z", "male", *covariates] if adjust else []) + (["eicu"] if pooled else [])
    term = feature + "_z"
    if product:
        x["interaction"] = x[feature + "_z"] * x[product]
        terms += ([product] if product not in terms else []) + ["interaction"]
        term = "interaction"
    model = sm.GLM(x[outcome], sm.add_constant(x[terms].astype(float), has_constant="add"), family=sm.families.Binomial())
    fit = (model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x.site)[0]})
           if pooled else model.fit(cov_type="HC3"))
    low, high = np.exp(fit.conf_int().loc[term])
    out.update({"or": round(float(np.exp(fit.params[term])), 2), "low": round(float(low), 2),
                "high": round(float(high), 2), "p": float(f"{fit.pvalues[term]:.3g}")})
    if product:
        other = product
        low, high = np.exp(fit.conf_int().loc[other])
        out["main_effect"] = {"term": other, "or": round(float(np.exp(fit.params[other])), 2),
                              "low": round(float(low), 2), "high": round(float(high), 2)}
    return out


def covariate_odds_ratio(frame, covariate, outcome="late_abd"):
    x = frame[[outcome, "age", "male", "gcs_first", covariate]].dropna().copy()
    for v in ("gcs_first", "age"):
        x[v] = (x[v] - x[v].mean()) / x[v].std(ddof=0)
    terms = x[["gcs_first", "age", "male", covariate]].astype(float)
    fit = sm.GLM(x[outcome], sm.add_constant(terms, has_constant="add"), family=sm.families.Binomial()).fit(cov_type="HC3")
    low, high = np.exp(fit.conf_int().loc[covariate])
    return {"or": round(float(np.exp(fit.params[covariate])), 2), "low": round(float(low), 2), "high": round(float(high), 2)}


def added_auc(frame, base, add, outcome="late_abd", repeats=20, boots=2000):
    """Cross-validated AUC with and without `add`, with a bootstrap CI for the difference."""
    x = frame[list(base) + [add, outcome]].dropna()
    y = x[outcome].to_numpy()

    def out_of_fold(cols):
        total = np.zeros(len(y))
        z = x[cols].to_numpy(float)
        for k in range(repeats):
            for train, test in StratifiedKFold(5, shuffle=True, random_state=k).split(z, y):
                mean, sd = z[train].mean(0), z[train].std(0)
                sd[sd == 0] = 1
                model = LogisticRegression(C=np.inf, max_iter=5000).fit((z[train] - mean) / sd, y[train])
                total[test] += model.predict_proba((z[test] - mean) / sd)[:, 1]
        return total / repeats

    a, b = out_of_fold(list(base)), out_of_fold(list(base) + [add])
    rng = np.random.default_rng(1)
    diffs = []
    for _ in range(boots):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            diffs.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    return {"n": len(y), "events": int(y.sum()), "auc_without": round(float(roc_auc_score(y, a)), 4),
            "auc_with": round(float(roc_auc_score(y, b)), 4), "diff": round(float(roc_auc_score(y, b) - roc_auc_score(y, a)), 4),
            "low": round(float(np.percentile(diffs, 2.5)), 4), "high": round(float(np.percentile(diffs, 97.5)), 4)}


def proportion(k, n):
    low, high = proportion_confint(k, n, method="wilson")
    return {"events": int(k), "n": int(n), "pct": round(100 * k / n, 1),
            "low": round(100 * low, 1), "high": round(100 * high, 1)}


def threshold(frame, feature, cut, boots=2000):
    x = frame[[feature, "late_abd"]].dropna()
    y, positive = x.late_abd.to_numpy(int), x[feature].to_numpy() <= cut

    def measures(yy, pp):
        tp, tn = np.sum(pp & (yy == 1)), np.sum(~pp & (yy == 0))
        return np.array([tp / (yy == 1).sum(), tn / (yy == 0).sum(), tp / pp.sum(), tn / (~pp).sum()])

    rng = np.random.default_rng(20260804)
    samples = [measures(y[i], positive[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(boots))]
    low, high = np.nanpercentile(samples, [2.5, 97.5], axis=0)
    point = measures(y, positive)
    return {name: [round(100 * point[j], 1), round(100 * low[j], 1), round(100 * high[j], 1)]
            for j, name in enumerate(["sensitivity", "specificity", "ppv", "npv"])}


def analyse(m, e, eligible):
    both = pd.concat([m, e], ignore_index=True)
    both["eicu"] = both.database.eq("eICU").astype(int)
    out = {}
    frames = [("MIMIC-IV", m), ("eICU", e), ("pooled", both)]

    for db, frame in frames:
        first = frame.dropna(subset=["gcs_first"])
        out[f"cohort|{db}"] = {
            "n": len(frame), "events": int(frame.late_abd.sum()), "gcs_available": len(first),
            "delirium": int(frame.late_delirium.sum()), "coma": int(frame.late_coma.sum()),
            "age_quartiles": frame.age.quantile([.25, .5, .75]).tolist(), "male": int(frame.male.sum()),
            "gcs_quartiles": first.gcs_first.quantile([.25, .5, .75]).tolist(),
            "gcs15": int(first.gcs_first.eq(15).sum())}
        for o in OUTCOMES:
            out[f"adjusted|{db}|{o}"] = odds_ratio(frame, o)
            out[f"unadjusted|{db}|{o}"] = odds_ratio(frame, o, adjust=False)
            out[f"lowest|{db}|{o}"] = odds_ratio(frame, o, feature="gcs_min")
        for label, select in [("15", first.gcs_first.eq(15)), ("13-14", first.gcs_first.between(13, 14)),
                              ("<=12", first.gcs_first.le(12))]:
            out[f"risk|{db}|{label}"] = proportion(first[select].late_abd.sum(), select.sum())
        low = frame.dropna(subset=["gcs_min"])
        for label, select in [("15", low.gcs_min.eq(15)), ("13-14", low.gcs_min.between(13, 14)),
                              ("<=12", low.gcs_min.le(12))]:
            out[f"risk_lowest|{db}|{label}"] = proportion(low[select].late_abd.sum(), select.sum())
    for o in OUTCOMES:
        out[f"database_interaction|{o}"] = odds_ratio(both, o, product="eicu")

    first = both.dropna(subset=["gcs_first"])
    out["events_with_gcs15"] = proportion(first[first.gcs_first.eq(15)].late_abd.sum(), first.late_abd.sum())
    lowest = both.dropna(subset=["gcs_min"])
    out["events_with_lowest15"] = proportion(lowest[lowest.gcs_min.eq(15)].late_abd.sum(), lowest.late_abd.sum())
    for feature in ("gcs_first", "gcs_min"):
        for cut in (14, 12):
            out[f"threshold|{feature}|{cut}"] = threshold(both, feature, cut)

    # MIMIC-IV: sedation and ventilation.
    out["sedation"] = {
        "sedated": int(m.sed.sum()), "ventilated": int(m.vent.sum()),
        "median_gcs_sedated": float(m[m.sed.eq(1)].gcs_first.median()),
        "median_gcs_unsedated": float(m[m.sed.eq(0)].gcs_first.median()),
        "events_sedated": int(m[m.sed.eq(1)].late_abd.sum()), "events_unsedated": int(m[m.sed.eq(0)].late_abd.sum()),
        "first12_n": int(m.gcs_first.le(12).sum()), "first12_sedated": int(m[m.gcs_first.le(12)].sed.sum())}
    restrictions = {"all": m, "no_vent": m[m.vent.eq(0)], "no_sed": m[m.sed.eq(0)],
                    "neither": m[m.vent.eq(0) & m.sed.eq(0)], "sedated_only": m[m.sed.eq(1)]}
    for name, frame in restrictions.items():
        for o in OUTCOMES + ["late_coma_repeated"]:
            for feature in ("gcs_first", "gcs_min"):
                out[f"restriction|{name}|{o}|{feature}"] = odds_ratio(frame, o, feature=feature)
    out["sedative_adjusted"] = odds_ratio(m, "late_abd", covariates=("sed",))
    # Sensitivity: exclude stays with no assessment after hour 24.
    seen = m[m.assessed_later.eq(1)]
    out["assessed|n"] = {"assessed": len(seen), "not_assessed": len(m) - len(seen)}
    out["assessed|all"] = odds_ratio(seen, "late_abd")
    out["assessed|no_sed"] = odds_ratio(seen[seen.sed.eq(0)], "late_abd")
    out["assessed|sedative_adjusted"] = odds_ratio(seen, "late_abd", covariates=("sed",))
    out["sedative_odds_ratio"] = covariate_odds_ratio(m, "sed")
    out["sedative_ventilation_adjusted"] = odds_ratio(m, "late_abd", covariates=("sed", "vent"))
    out["sedative_interaction"] = odds_ratio(m, "late_abd", product="sed")

    g = m.dropna(subset=["gcs_first"])
    for s, name in [(0, "unsedated"), (1, "sedated")]:
        for label, select in [("15", g.gcs_first.eq(15)), ("below15", g.gcs_first.lt(15))]:
            part = g[g.sed.eq(s) & select]
            out[f"strata|{name}|{label}"] = proportion(part.late_abd.sum(), len(part))

    # Added discrimination.
    expanded = ["age", "male", "elixhauser_score", "other_neurological", "direct_icu_admission", "mh_any"]
    out["auc|pooled|age+sex+database"] = added_auc(both, ["age", "male", "eicu"], "gcs_first")
    out["auc|MIMIC-IV|age+sex"] = added_auc(m, ["age", "male"], "gcs_first")
    out["auc|eICU|age+sex"] = added_auc(e, ["age", "male"], "gcs_first")
    out["auc|MIMIC-IV|expanded"] = added_auc(m, expanded, "gcs_first")
    out["auc|MIMIC-IV|expanded_lowest"] = added_auc(m, expanded, "gcs_min")
    out["auc|MIMIC-IV|age+sex+sedative"] = added_auc(m, ["age", "male", "sed"], "gcs_first")
    out["auc|MIMIC-IV|age+sex+sedative+ventilation"] = added_auc(m, ["age", "male", "sed", "vent"], "gcs_first")
    out["auc|MIMIC-IV|sedative_added_to_gcs"] = added_auc(m, ["age", "male", "gcs_first"], "sed")

    # Procedure-supported subsets.
    subsets = {"procedure": m.procedure_confirmed.eq(1), "procedure_before_icu": m.procedure_preicu_confirmed.eq(1),
               "pacu_and_procedure": m.pacu_before_icu.eq(1) & m.procedure_confirmed.eq(1)}
    for name, select in subsets.items():
        for feature in ("gcs_first", "gcs_min"):
            out[f"subset|{name}|{feature}"] = odds_ratio(m[select], "late_abd", feature=feature)

    # First-to-last decline of at least 2 points.
    t = m.dropna(subset=["gcs_first", "gcs_last"]).copy()
    t["decline"] = t.gcs_last.sub(t.gcs_first).le(-2).astype(int)
    out["decline|sedated"] = [int(t[t.decline.eq(1)].sed.sum()), int(t.decline.sum())]
    for name, select in [("all", t.index == t.index), ("no_vent", t.vent.eq(0)), ("no_sed", t.sed.eq(0)),
                         ("neither", t.vent.eq(0) & t.sed.eq(0))]:
        part = t[select]
        for value in (0, 1):
            group = part[part.decline.eq(value)]
            out[f"decline|{name}|{value}"] = proportion(group.late_abd.sum(), len(group))
    out["decline|adjusted"] = covariate_odds_ratio(t, "decline")

    # eICU surveillance selection.
    observed = flag(eligible.late_outcome_observed).eq(1)
    measures = {"icu_los_days": pd.to_numeric(eligible.unitdischargeoffset, errors="coerce") / 1440,
                "first_gcs": pd.to_numeric(eligible.gcs_first_24h, errors="coerce"),
                "gcs_available": eligible.gcs_n_24h.gt(0).astype(float),
                "pain_available": eligible.pain_n_24h.gt(0).astype(float),
                "or_pacu_source": eligible.unitadmitsource.astype(str).str.contains("Operating Room|PACU", case=False).astype(float),
                "hospital_mortality": eligible.unitdischargestatus.eq("Expired").astype(float)}
    for name, s in measures.items():
        a, b = s[observed].dropna(), s[~observed].dropna()
        smd = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
        out[f"selection|{name}"] = {"assessed": round(float(a.mean()), 4), "not_assessed": round(float(b.mean()), 4),
                                    "smd": round(float(smd), 2)}
    out["selection|n"] = [int(observed.sum()), int((~observed).sum())]
    return out


def main(argv):
    root = Path(argv[0]) if argv else Path(__file__).resolve().parent
    out = analyse(*load(root))
    Path("first_gcs_manuscript_results.json").write_text(json.dumps(out, indent=1))
    for key, value in out.items():
        print(key, value)


if __name__ == "__main__":
    main(sys.argv[1:])
