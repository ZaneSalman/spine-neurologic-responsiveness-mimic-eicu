import json, sys, re
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'.python_deps'))
import numpy as np, pandas as pd
import statsmodels.api as sm

emar=pd.read_csv(HERE/'cohort_emar_48h.csv.gz',low_memory=False)
detail=pd.read_csv(HERE/'cohort_emar_detail_48h.csv.gz',low_memory=False)
cohort=pd.read_csv(HERE/'analytic_cohort_value_level.csv',low_memory=False)

pattern=r'morphine|fentanyl|hydromorphone|dilaudid|oxycodone|hydrocodone|methadone|codeine|tramadol|meperidine|demerol'
opioid=emar[
    emar.medication.fillna('').str.contains(pattern,case=False,regex=True)
    & emar.event_txt.fillna('').str.contains(r'Administered|Applied',case=False,regex=True)
    & (emar.hours_from_icu>=0) & (emar.hours_from_icu<24)
].copy()

detail_cols=['dose_given','dose_given_unit','product_amount_given','product_unit','product_description','route','infusion_rate','infusion_rate_unit']
def first_nonnull(s):
    s=s.dropna(); return s.iloc[0] if len(s) else np.nan
agg=detail[detail.emar_id.isin(set(opioid.emar_id))].groupby('emar_id')[detail_cols].agg(first_nonnull)
events=opioid.merge(agg,on='emar_id',how='left',validate='one_to_one')
events['dose_num']=pd.to_numeric(events.dose_given,errors='coerce')

def convert(row):
    med=str(row.medication).lower(); unit=str(row.dose_given_unit).lower(); route=str(row.route).upper(); dose=row.dose_num
    if pd.isna(dose): return (np.nan,'missing dose')
    if 'guaifenesin' in med or '% of current' in unit: return (np.nan,'nonconvertible formulation/unit')
    if 'fentanyl patch' in med and unit=='mcg/h': return (dose*2.4,'fentanyl transdermal')
    if 'fentanyl' in med and unit=='mcg': return (dose*0.3,'fentanyl IV/bolus')
    if ('hydromorphone' in med or 'dilaudid' in med) and unit=='mg':
        return (dose*(4 if route in ('PO','NG') else 20),'hydromorphone '+('enteral' if route in ('PO','NG') else 'parenteral inferred'))
    if 'morphine' in med and unit=='mg':
        oral=(' ir' in med or 'sr ' in med or 'ms contin' in med or route in ('PO','NG'))
        return (dose*(1 if oral else 3),'morphine '+('enteral' if oral else 'parenteral inferred'))
    if 'oxycodone' in med:
        if unit=='mg': return (dose*1.5,'oxycodone enteral')
        if unit=='tab' and '5mg' in med: return (dose*5*1.5,'oxycodone combination tablet')
    if 'hydrocodone' in med and unit=='tab': return (dose*5,'hydrocodone 5-mg combination tablet')
    if 'tramadol' in med and unit=='mg': return (dose*0.1,'tramadol enteral')
    if 'codeine sulfate' in med and unit=='mg': return (dose*0.15,'codeine enteral')
    if 'methadone' in med and unit=='mg': return (dose*4.7,'methadone; sensitivity')
    if ('meperidine' in med or 'demerol' in med) and unit=='mg': return (dose*0.1,'meperidine')
    return (np.nan,'unmapped')

converted=events.apply(convert,axis=1,result_type='expand'); converted.columns=['mme','conversion_rule']
events=pd.concat([events,converted],axis=1)
events.to_csv(HERE/'opioid_emar_events_converted.csv',index=False)

coverage={
 'opioid_admin_events':int(len(events)), 'patients_with_admin':int(events.subject_id.nunique()),
 'convertible_events':int(events.mme.notna().sum()), 'convertible_event_pct':float(100*events.mme.notna().mean()),
 'patients_with_any_emar_48h':int(emar.subject_id.nunique()), 'patient_emar_coverage_pct':float(100*emar.subject_id.nunique()/cohort.subject_id.nunique()),
 'unconverted':events.loc[events.mme.isna(),['medication','dose_given','dose_given_unit','route','conversion_rule']].fillna('').to_dict('records'),
}

summary=events.groupby('stay_id').agg(opioid_admin_n=('emar_id','size'),mme_24h=('mme','sum'),converted_n=('mme','count'))
auditable=set(emar.subject_id.unique())
df=cohort.copy(); df['emar_auditable']=df.subject_id.isin(auditable).astype(int)
df=df.merge(summary,on='stay_id',how='left',validate='one_to_one')
for c in ['opioid_admin_n','mme_24h','converted_n']: df[c]=df[c].fillna(0)
df['any_opioid']=(df.opioid_admin_n>0).astype(int); df['log_mme']=np.log1p(df.mme_24h)

def z(s): return (s-s.mean())/s.std(ddof=0)
base=['age','male','elixhauser_score','gcs_admission','other_neurological','direct_icu_admission']
def model(name,extra):
    cols=['late_abd','incident_abd_risk','mh_any']+base+extra
    x=df.loc[(df.incident_abd_risk==1)&(df.emar_auditable==1),cols].dropna().copy()
    for c in ['age','elixhauser_score','gcs_admission','pain_mean','log_mme','opioid_admin_n']:
        if c in x: x[c+'_z']=z(x[c])
    terms=[]
    for c in extra:
        terms.append(c+'_z' if c in ['pain_mean','log_mme','opioid_admin_n'] else c)
    terms+=['mh_any','age_z','male','elixhauser_score_z','gcs_admission_z','other_neurological','direct_icu_admission']
    X=sm.add_constant(x[terms],has_constant='add'); m=sm.GLM(x.late_abd,X,family=sm.families.Binomial()).fit(cov_type='HC3'); ci=m.conf_int()
    return [{
      'model':name,'n':int(len(x)),'events':int(x.late_abd.sum()),'term':t,'or':float(np.exp(m.params[t])),
      'ci_low':float(np.exp(ci.loc[t,0])),'ci_high':float(np.exp(ci.loc[t,1])),'p':float(m.pvalues[t]),'aic':float(m.aic)
    } for t in terms]

models=[]
models+=model('pain_mme_joint',['pain_mean','log_mme'])
models+=model('pain_admin_count_joint',['pain_mean','opioid_admin_n'])
models+=model('pain_any_opioid_joint',['pain_mean','any_opioid'])

# Residual discordance: pain higher than expected given opioid exposure and baseline covariates.
x=df.loc[(df.incident_abd_risk==1)&(df.emar_auditable==1),['late_abd','pain_mean','log_mme','mh_any']+base].dropna().copy()
for c in ['pain_mean','log_mme','age','elixhauser_score','gcs_admission']: x[c+'_z']=z(x[c])
expected_terms=['log_mme_z','age_z','male','elixhauser_score_z','gcs_admission_z','other_neurological','direct_icu_admission']
ols=sm.OLS(x.pain_mean_z,sm.add_constant(x[expected_terms],has_constant='add')).fit()
x['discordance_residual']=ols.resid
terms=['discordance_residual','mh_any']+expected_terms[1:]
glm=sm.GLM(x.late_abd,sm.add_constant(x[terms],has_constant='add'),family=sm.families.Binomial()).fit(cov_type='HC3'); ci=glm.conf_int()
for t in terms:
    models.append({'model':'residual_pain_opioid_discordance','n':int(len(x)),'events':int(x.late_abd.sum()),'term':t,'or':float(np.exp(glm.params[t])),'ci_low':float(np.exp(ci.loc[t,0])),'ci_high':float(np.exp(ci.loc[t,1])),'p':float(glm.pvalues[t]),'aic':float(glm.aic)})

df.to_csv(HERE/'analytic_cohort_with_emar_opioids.csv',index=False)
pd.DataFrame(models).to_csv(HERE/'opioid_adjusted_model_results.csv',index=False)
(HERE/'opioid_conversion_audit.json').write_text(json.dumps(coverage,indent=2))
print(json.dumps(coverage,indent=2))
print(df.loc[df.emar_auditable==1,['mme_24h','opioid_admin_n']].describe().to_string())
print(pd.DataFrame(models).query("term in ['pain_mean_z','log_mme_z','opioid_admin_n_z','any_opioid','discordance_residual','mh_any']").to_string(index=False))
