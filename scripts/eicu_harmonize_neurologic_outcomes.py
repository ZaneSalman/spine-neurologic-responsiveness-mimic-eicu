from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
cohort=pd.read_csv(ROOT/'eicu_candidate_spine_cohort.csv')
chart=pd.read_csv(ROOT/'eicu_spine_nursechart_candidates.csv.gz',low_memory=False)

def numeric(x): return pd.to_numeric(x,errors='coerce')

# GCS total fields.
gcs=chart[((chart.nursingchartcelltypevallabel.eq('Glasgow coma score')) &
           (chart.nursingchartcelltypevalname.eq('GCS Total'))) |
          chart.nursingchartcelltypevallabel.eq('Score (Glasgow Coma Scale)')].copy()
gcs['value']=numeric(gcs.nursingchartvalue)
gcs=gcs[gcs.value.between(3,15)]

# Numeric pain fields only; goals, binary pain presence, and invalid sentinels excluded.
pain=chart[(chart.nursingchartcelltypevallabel.eq('Pain Score/Goal')) &
           (chart.nursingchartcelltypevalname.eq('Pain Score'))].copy()
pain['value']=numeric(pain.nursingchartvalue)
pain=pain[pain.value.between(0,10)]

# RASS: paired scale/score field plus explicitly named RASS/sedation-score fields.
rass=chart[((chart.nursingchartcelltypevallabel.eq('Sedation Scale/Score/Goal')) &
            chart.nursingchartcelltypevalname.eq('Sedation Score')) |
           chart.nursingchartcelltypevallabel.isin(['RASS','SEDATION SCORE'])].copy()
rass['value']=numeric(rass.nursingchartvalue)
rass=rass[rass.value.between(-5,4)]

# CAM-ICU/ICDSC score rows are paired to a same-offset named scale row.
delirium_all=chart[chart.nursingchartcelltypevallabel.eq('Delirium Scale/Score')].copy()
scales=delirium_all[delirium_all.nursingchartcelltypevalname.eq('Delirium Scale')][['patientunitstayid','nursingchartoffset','nursingchartvalue']].rename(columns={'nursingchartvalue':'scale'})
scores=delirium_all[delirium_all.nursingchartcelltypevalname.eq('Delirium Score')].merge(scales,on=['patientunitstayid','nursingchartoffset'],how='left',validate='many_to_many')
scores['score_norm']=scores.nursingchartvalue.astype(str).str.strip().str.lower()
scores['delirium_positive']=scores.score_norm.eq('yes')
scores['delirium_negative']=scores.score_norm.eq('no')
delirium=scores[(scores.delirium_positive|scores.delirium_negative)&scores.scale.astype(str).str.upper().isin(['CAM-ICU','ICDSC'])].copy()

rows=[]
for p in cohort.itertuples():
    sid=p.patientunitstayid; discharge=p.unitdischargeoffset if pd.notna(p.unitdischargeoffset) else 10080
    end=min(float(discharge),10080)
    gi=gcs[gcs.patientunitstayid.eq(sid)]; pi=pain[pain.patientunitstayid.eq(sid)]
    ri=rass[rass.patientunitstayid.eq(sid)]; di=delirium[delirium.patientunitstayid.eq(sid)]
    early_r=ri[ri.nursingchartoffset.between(0,1439)]; late_r=ri[ri.nursingchartoffset.between(1440,end)]
    early_d=di[di.nursingchartoffset.between(0,1439)]; late_d=di[di.nursingchartoffset.between(1440,end)]
    early_abd=bool((early_r.value<=-4).any() or early_d.delirium_positive.any())
    late_observed=bool(len(late_r) or len(late_d))
    late_abd=bool((late_r.value<=-4).any() or late_d.delirium_positive.any()) if late_observed else np.nan
    g0=gi[gi.nursingchartoffset.between(0,1439)]; p0=pi[pi.nursingchartoffset.between(0,1439)]
    rows.append({'patientunitstayid':sid,'early_abd':int(early_abd),'late_outcome_observed':int(late_observed),'late_abd':late_abd,
                 'pain_n_24h':len(p0),'pain_mean_24h':p0.value.mean(),'gcs_n_24h':len(g0),'gcs_first_24h':g0.sort_values('nursingchartoffset').value.iloc[0] if len(g0) else np.nan,
                 'gcs_mean_24h':g0.value.mean(),'rass_n_24h':len(early_r),'delirium_n_24h':len(early_d),
                 'late_rass_n':len(late_r),'late_delirium_n':len(late_d),
                 'late_coma':int((late_r.value<=-4).any()) if late_observed else np.nan,
                 'late_delirium':int(late_d.delirium_positive.any()) if late_observed else np.nan})

out=cohort.merge(pd.DataFrame(rows),on='patientunitstayid',validate='one_to_one')
out.to_csv(ROOT/'eicu_spine_outcome_feasibility_cohort.csv',index=False)
risk=out[(out.early_abd.eq(0))&out.late_outcome_observed.eq(1)]
quality={
 'cohort_n':len(out),'hospitals':int(out.hospitalid.nunique()),
 'first24_coverage':{'pain':int(out.pain_n_24h.gt(0).sum()),'gcs':int(out.gcs_n_24h.gt(0).sum()),'rass':int(out.rass_n_24h.gt(0).sum()),'delirium':int(out.delirium_n_24h.gt(0).sum())},
 'early_abd':int(out.early_abd.sum()),
 'late_outcome_observed_after_24h':int(out.late_outcome_observed.sum()),
 'incident_risk_n':len(risk),'incident_events':int(risk.late_abd.sum()),
 'incident_delirium_events':int(risk.late_delirium.sum()),'incident_coma_events':int(risk.late_coma.sum()),
 'incident_risk_hospitals':int(risk.hospitalid.nunique()),
 'incident_risk_pain_coverage':int(risk.pain_n_24h.gt(0).sum()),
 'incident_risk_gcs_coverage':int(risk.gcs_n_24h.gt(0).sum()),
 'delirium_pairing':{'score_rows':len(scores),'paired_recognized_rows':len(delirium),'paired_stays':int(delirium.patientunitstayid.nunique())},
}
(ROOT/'eicu_outcome_feasibility_results.json').write_text(json.dumps(quality,indent=2))
print(json.dumps(quality,indent=2))
