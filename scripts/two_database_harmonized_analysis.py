from pathlib import Path
import json,sys,warnings
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.python_deps'))
import numpy as np,pandas as pd,statsmodels.api as sm
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
warnings.filterwarnings('ignore')

def z(s): return (s-s.mean())/s.std(ddof=0)
def fit(frame,feature,cluster=None,interaction=False):
    cols=['late_abd','age','male',feature,'database']
    x=frame[cols+(['site'] if cluster else [])].dropna().copy()
    x['age_z']=x.groupby('database').age.transform(z); x['feature_z']=x.groupby('database')[feature].transform(z)
    x['eicu']=(x.database=='eICU').astype(int)
    terms=['feature_z','age_z','male']
    if x.database.nunique()>1: terms.append('eicu')
    if interaction: x['feature_eicu']=x.feature_z*x.eicu; terms.append('feature_eicu')
    model=sm.GLM(x.late_abd.astype(int),sm.add_constant(x[terms]),family=sm.families.Binomial())
    result=model.fit(cov_type='cluster',cov_kwds={'groups':x[cluster]}) if cluster else model.fit(cov_type='HC3')
    term='feature_eicu' if interaction else 'feature_z'; ci=result.conf_int().loc[term]
    return result,x,{'n':len(x),'events':int(x.late_abd.sum()),'or':float(np.exp(result.params[term])),'low':float(np.exp(ci.iloc[0])),'high':float(np.exp(ci.iloc[1])),'p':float(result.pvalues[term])}

# MIMIC primary incident-risk cohort.
m=pd.read_csv(ROOT/'analytic_cohort_dynamic_trajectories.csv')
m=m[m.incident_abd_risk.eq(1)].copy(); m['database']='MIMIC-IV';m['site']='MIMIC-IV';m['pain_early']=m.pain_mean
# First charted total GCS (gcs_admission is the lowest first-24h total). Run make_first_gcs.py first.
m=m.merge(pd.read_csv(ROOT/'mimic_first_gcs.csv')[['stay_id','gcs_first']],on='stay_id',how='left',validate='one_to_one')
m=m[['subject_id','late_abd','age','male','database','site','gcs_first','pain_early']]

# eICU exact harmonized outcome-surveillance cohort.
e=pd.read_csv(ROOT/'eicu_spine_outcome_feasibility_cohort.csv')
e=e[(e.early_abd.eq(0))&e.late_outcome_observed.eq(1)].copy();e['age']=pd.to_numeric(e.age.replace({'> 89':'90'}),errors='coerce');e['male']=e.gender.eq('Male').astype(int);e['database']='eICU';e['site']='eICU-'+e.hospitalid.astype(str);e['pain_early']=e.pain_mean_24h
# Reconstruct first valid GCS in hours 0-24.
c=pd.read_csv(ROOT/'eicu_spine_nursechart_candidates.csv.gz',low_memory=False)
gm=((c.nursingchartcelltypevallabel.eq('Glasgow coma score')&c.nursingchartcelltypevalname.eq('GCS Total'))|c.nursingchartcelltypevallabel.eq('Score (Glasgow Coma Scale)'))
g=c[gm&c.nursingchartoffset.between(0,1439)].copy();g['value']=pd.to_numeric(g.nursingchartvalue,errors='coerce');g=g[g.value.between(3,15)].sort_values('nursingchartoffset').groupby('patientunitstayid',as_index=False).first()[['patientunitstayid','value']].rename(columns={'value':'gcs_first'})
e=e.merge(g,on='patientunitstayid',how='left',validate='one_to_one');e=e.rename(columns={'patientunitstayid':'subject_id'});e=e[['subject_id','late_abd','age','male','database','site','gcs_first','pain_early']]

combined=pd.concat([m,e],ignore_index=True);combined.to_csv(ROOT/'two_database_harmonized_cohort.csv',index=False)
results={}
for feature in ['gcs_first','pain_early']:
    for db in ['MIMIC-IV','eICU']:
        _,_,r=fit(combined[combined.database.eq(db)],feature);results[f'{feature}__{db}']=r
    _,_,r=fit(combined,feature,cluster='site');results[f'{feature}__pooled']=r
    _,_,r=fit(combined,feature,cluster='site',interaction=True);results[f'{feature}__interaction']=r

quality={'mimic_n':len(m),'mimic_events':int(m.late_abd.sum()),'eicu_n':len(e),'eicu_events':int(e.late_abd.sum()),'combined_n':len(combined),'combined_events':int(combined.late_abd.sum()),'combined_sites':int(combined.site.nunique()),'complete':{f:int(combined[f].notna().sum()) for f in ['gcs_first','pain_early']},'complete_events':{f:int(combined.loc[combined[f].notna(),'late_abd'].sum()) for f in ['gcs_first','pain_early']}}
(ROOT/'two_database_results.json').write_text(json.dumps({'quality':quality,'models':results},indent=2))

# Compact forest plot; log scale is appropriate for odds ratios.
fig,axes=plt.subplots(1,2,figsize=(10.2,4.8),sharey=False)
labels=['MIMIC-IV','eICU','Pooled']
for ax,(feature,title) in zip(axes,[('gcs_first','Higher early GCS'),('pain_early','Higher early pain')]):
    rs=[results[f'{feature}__MIMIC-IV'],results[f'{feature}__eICU'],results[f'{feature}__pooled']]
    y=np.arange(3)[::-1]; est=np.array([r['or'] for r in rs]);lo=np.array([r['low'] for r in rs]);hi=np.array([r['high'] for r in rs])
    ax.errorbar(est,y,xerr=[est-lo,hi-est],fmt='o',color='#2468A2',ecolor='#6E91AE',capsize=4,lw=1.5)
    ax.axvline(1,color='#555',ls='--',lw=1);ax.set_xscale('log');ax.set_yticks(y,labels);ax.set_title(title,loc='left',fontweight='bold');ax.set_xlabel('Adjusted odds ratio per within-database SD')
    ax.grid(axis='x',color='#ddd',lw=.7);ax.spines[['top','right','left']].set_visible(False)
    for yy,r in zip(y,rs): ax.text(r['high']*1.06,yy,f"{r['or']:.2f} ({r['low']:.2f}-{r['high']:.2f})",va='center',fontsize=8)
    ax.set_xlim(.1,2.4);ax.set_xticks([.1,.25,.5,1,2]);ax.set_xticklabels(['0.10','0.25','0.50','1.00','2.00']);ax.xaxis.set_minor_formatter(NullFormatter())
fig.suptitle('Harmonized two-database associations with incident acute brain dysfunction',x=.06,ha='left',fontweight='bold',fontsize=13)
fig.text(.06,.01,'Models adjust for age and sex; pooled estimates include database and cluster by hospital/site. eICU includes only patients with documented outcome surveillance.',fontsize=8,color='#444')
fig.tight_layout(rect=[0,.06,1,.93]);fig.savefig(ROOT/'figures'/'Figure_5_Two_Database_Associations.png',dpi=300,bbox_inches='tight');fig.savefig(ROOT/'figures'/'Figure_5_Two_Database_Associations.svg',bbox_inches='tight')
print(json.dumps({'quality':quality,'models':results},indent=2))
