from pathlib import Path
import json, sys, warnings
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.python_deps'))
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import fisher_exact, mannwhitneyu
warnings.filterwarnings('ignore')

def z(s):
    sd=s.std(ddof=0);return (s-s.mean())/sd if sd else s*0

def fit_gcs(frame,outcome):
    cols=[outcome,'gcs_first','age','male']
    x=frame[cols].dropna().copy()
    if len(x)<20 or x[outcome].sum()<3:return {'n':len(x),'events':int(x[outcome].sum()),'estimable':False}
    for c in ['gcs_first','age']:x[c+'_z']=z(x[c])
    terms=['gcs_first_z','age_z','male']
    m=sm.GLM(x[outcome].astype(int),sm.add_constant(x[terms].astype(float),has_constant='add'),family=sm.families.Binomial()).fit(cov_type='HC3')
    ci=m.conf_int().loc['gcs_first_z']
    return {'n':len(x),'events':int(x[outcome].sum()),'or':float(np.exp(m.params.gcs_first_z)),
            'low':float(np.exp(ci.iloc[0])),'high':float(np.exp(ci.iloc[1])),'p':float(m.pvalues.gcs_first_z),'estimable':True}

def smd_cont(a,b):
    a=pd.to_numeric(a,errors='coerce').dropna();b=pd.to_numeric(b,errors='coerce').dropna()
    den=np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
    return float((a.mean()-b.mean())/den) if den else 0.0

def smd_bin(a,b):
    a=pd.to_numeric(a,errors='coerce').dropna();b=pd.to_numeric(b,errors='coerce').dropna();p1=a.mean();p0=b.mean();den=np.sqrt((p1*(1-p1)+p0*(1-p0))/2)
    return float((p1-p0)/den) if den else 0.0

dyn=pd.read_csv(ROOT/'analytic_cohort_dynamic_trajectories.csv')
proc=pd.read_csv(ROOT/'analytic_cohort_procedure_enhanced.csv')
m=dyn.merge(proc[['stay_id','invasive_vent_any_24h','invasive_vent_minutes_24h','pacu_before_icu','procedure_confirmed','procedure_preicu_confirmed','pre_icu_careunit']],on='stay_id',how='left',validate='one_to_one')
m=m[m.incident_abd_risk.eq(1)].copy()
# First charted total GCS (gcs_admission is the lowest first-24h total). Run make_first_gcs.py first.
m=m.merge(pd.read_csv(ROOT/'mimic_first_gcs.csv')[['stay_id','gcs_first']],on='stay_id',how='left',validate='one_to_one')

# Strict coma: at least two RASS -4/-5 measurements separated by >=60 minutes during hours 24-168.
v=pd.read_csv(ROOT/'value_level_chartevents_7d.csv.gz',usecols=['stay_id','charttime','hours_from_icu','domain','valuenum'])
r=v[v.domain.eq('rass')&v.hours_from_icu.between(24,168,inclusive='both')&v.valuenum.isin([-4,-5])].copy();r['charttime']=pd.to_datetime(r.charttime)
strict=[]
for stay,g in r.sort_values('charttime').groupby('stay_id'):
    times=g.charttime.dropna(); strict.append((stay,int(len(times)>=2 and (times.max()-times.min()).total_seconds()>=3600),len(times)))
strict=pd.DataFrame(strict,columns=['stay_id','late_coma_repeated','deep_rass_n_24_168'])
m=m.merge(strict,on='stay_id',how='left',validate='one_to_one');m[['late_coma_repeated','deep_rass_n_24_168']]=m[['late_coma_repeated','deep_rass_n_24_168']].fillna(0).astype(int)

restrictions={
 'all_incident_risk':m,
 'no_early_invasive_ventilation':m[m.invasive_vent_any_24h.fillna(0).eq(0)],
 'no_early_sedative':m[m.sedative_any_24h.fillna(0).eq(0)],
 'no_early_ventilation_or_sedative':m[m.invasive_vent_any_24h.fillna(0).eq(0)&m.sedative_any_24h.fillna(0).eq(0)],
}
models={}
for name,f in restrictions.items():
    for outcome in ['late_abd','late_delirium','late_coma','late_coma_repeated']:
        models[f'{name}__{outcome}']=fit_gcs(f,outcome)

# Perioperative/procedure timing restrictions.
peri={
 'procedure_confirmed':m[m.procedure_confirmed.eq(1)],
 'procedure_preicu_confirmed':m[m.procedure_preicu_confirmed.eq(1)],
 'pacu_before_icu_and_procedure':m[m.pacu_before_icu.eq(1)&m.procedure_confirmed.eq(1)],
}
for name,f in peri.items():
    for outcome in ['late_abd','late_delirium','late_coma']:
        models[f'{name}__{outcome}']=fit_gcs(f,outcome)

# Pain-score missingness profile in the incident-risk cohort.
m['pain_observed']=m.pain_mean.notna().astype(int);yes=m[m.pain_observed.eq(1)];no=m[m.pain_observed.eq(0)]
pain_profile={'observed_n':len(yes),'missing_n':len(no),'observed_events':int(yes.late_abd.sum()),'missing_events':int(no.late_abd.sum()),'comparisons':{}}
for c in ['gcs_first','age','icu_los_days','sedative_event_n_24h','invasive_vent_minutes_24h']:
    pain_profile['comparisons'][c]={'observed_mean':float(pd.to_numeric(yes[c],errors='coerce').mean()),'missing_mean':float(pd.to_numeric(no[c],errors='coerce').mean()),'smd':smd_cont(yes[c],no[c])}
for c in ['male','mh_any','invasive_vent_any_24h','sedative_any_24h','late_abd','late_delirium','late_coma']:
    pain_profile['comparisons'][c]={'observed_pct':float(yes[c].mean()),'missing_pct':float(no[c].mean()),'smd':smd_bin(yes[c],no[c])}

# eICU documented-surveillance selection profile.
e=pd.read_csv(ROOT/'eicu_spine_outcome_feasibility_cohort.csv')
e['age_num']=pd.to_numeric(e.age.replace({'> 89':'90'}),errors='coerce');e['male']=e.gender.eq('Male').astype(int);e['mortality']=e.unitdischargestatus.eq('Expired').astype(int);e['unit_los_days']=pd.to_numeric(e.unitdischargeoffset,errors='coerce')/1440;e['gcs_available']=e.gcs_n_24h.gt(0).astype(int);e['pain_available']=e.pain_n_24h.gt(0).astype(int);e['or_source']=e.unitadmitsource.astype(str).str.contains('Operating Room|PACU',case=False,regex=True).astype(int)
obs=e[e.late_outcome_observed.eq(1)];un=e[e.late_outcome_observed.eq(0)]
selection={'eligible_n':len(e),'observed_n':len(obs),'unobserved_n':len(un),'comparisons':{}}
for c in ['age_num','unit_los_days','gcs_first_24h']:
    selection['comparisons'][c]={'observed_mean':float(obs[c].mean()),'unobserved_mean':float(un[c].mean()),'smd':smd_cont(obs[c],un[c])}
for c in ['male','mortality','gcs_available','pain_available','or_source']:
    selection['comparisons'][c]={'observed_pct':float(obs[c].mean()),'unobserved_pct':float(un[c].mean()),'smd':smd_bin(obs[c],un[c])}

out={'mimic_models':models,'strict_coma':{'deep_rass_rows':len(r),'stays_any_deep_rass':int(r.stay_id.nunique()),'repeated_coma_events':int(m.late_coma_repeated.sum())},'pain_missingness':pain_profile,'eicu_surveillance_selection':selection,
     'interpretation':{'smd':'Absolute standardized mean difference >=0.10 indicates potentially meaningful imbalance; these are descriptive, not hypothesis tests.','strict_coma':'At least two RASS -4/-5 readings separated by >=1 hour during hours 24-168.'}}
(ROOT/'remaining_limitations_results.json').write_text(json.dumps(out,indent=2))
m.to_csv(ROOT/'analytic_cohort_remaining_limitations.csv',index=False)
print(json.dumps(out,indent=2))
