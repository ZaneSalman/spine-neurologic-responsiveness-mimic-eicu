from pathlib import Path
import json
import re
import sys
import warnings

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.python_deps'))
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,brier_score_loss,roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
SEED=20260802; N_BOOT=1000; RNG=np.random.default_rng(SEED)

PATTERNS={
 'opioid_order':r'\b(hydromorphone|oxycodone|fentanyl|morphine|hydrocodone|codeine|tramadol|methadone|buprenorphine|meperidine)\b',
 'antidepressant_order':r'\b(sertraline|fluoxetine|citalopram|escitalopram|paroxetine|fluvoxamine|venlafaxine|duloxetine|bupropion|mirtazapine|trazodone|amitriptyline|nortriptyline|doxepin|imipramine|desipramine|clomipramine|phenelzine|tranylcypromine)\b',
 'antipsychotic_order':r'\b(quetiapine|haloperidol|olanzapine|risperidone|ziprasidone|aripiprazole|clozapine|chlorpromazine|lurasidone|paliperidone)\b',
 'benzodiazepine_order':r'\b(lorazepam|diazepam|midazolam|alprazolam|clonazepam|chlordiazepoxide|temazepam|oxazepam)\b',
 'mood_stabilizer_order':r'\b(lithium|valproate|valproic acid|divalproex|carbamazepine|lamotrigine)\b',
 'gabapentinoid_order':r'\b(gabapentin|pregabalin)\b',
}

cohort=pd.read_csv(ROOT/'analytic_cohort_labs_output_enhanced.csv')
dynamic=pd.read_csv(ROOT/'analytic_cohort_dynamic_trajectories.csv')
rx=pd.read_csv(ROOT/'cohort_prescriptions.csv.gz',low_memory=False)
poe=pd.read_csv(ROOT/'cohort_poe.csv.gz',low_memory=False)
cohort['intime']=pd.to_datetime(cohort.intime)
rx['starttime']=pd.to_datetime(rx.starttime,errors='coerce'); rx['stoptime']=pd.to_datetime(rx.stoptime,errors='coerce')
poe['ordertime']=pd.to_datetime(poe.ordertime,errors='coerce')

# POE id is the order key; retain the earliest order timestamp if repeated.
poe_time=poe.groupby('poe_id',as_index=False).agg(ordertime=('ordertime','min'),poe_rows=('poe_id','size'))
rx=rx.merge(poe_time,on='poe_id',how='left',validate='many_to_one')
rx=rx.merge(cohort[['hadm_id','intime']],on='hadm_id',how='inner',validate='many_to_one')
rx['drug_norm']=rx.drug.fillna('').str.lower().str.replace(r'[^a-z0-9]+',' ',regex=True).str.strip()
for col,pat in PATTERNS.items(): rx[col]=rx.drug_norm.str.contains(pat,regex=True)

rx['timestamp_reversed']=rx.starttime.notna() & rx.stoptime.notna() & rx.stoptime.lt(rx.starttime)
rx['active_at_icu']=rx.starttime.le(rx.intime) & (rx.stoptime.isna() | rx.stoptime.gt(rx.intime))
rx['ordered_by_icu']=rx.ordertime.le(rx.intime)
rx['active_order_valid']=rx.active_at_icu & rx.ordered_by_icu & ~rx.timestamp_reversed
rx['early_order']=rx.starttime.ge(rx.intime) & rx.starttime.lt(rx.intime+pd.Timedelta(hours=24)) & ~rx.timestamp_reversed

# Collapse duplicate prescription rows at pharmacy/order level before patient aggregation.
order_cols=['hadm_id','pharmacy_id','poe_id','active_order_valid','early_order']+list(PATTERNS)
orders=rx.groupby(['hadm_id','pharmacy_id','poe_id'],dropna=False,as_index=False).agg(
    **{c:(c,'max') for c in ['active_order_valid','early_order']+list(PATTERNS)},
    drug_norm=('drug_norm',lambda x:' | '.join(sorted(set(x))[:3]))
)

features=[]
for hadm_id,g in orders.groupby('hadm_id'):
    active=g[g.active_order_valid]
    early=g[g.early_order]
    row={'hadm_id':hadm_id,'active_order_n_at_icu':len(active),'early_order_n_24h':len(early)}
    for c in PATTERNS:
        row[f'active_{c}_at_icu']=int(active[c].any())
        row[f'early_{c}_24h']=int(early[c].any())
    row['active_psychotropic_order_at_icu']=int(active[[f for f in PATTERNS if f in {'antidepressant_order','antipsychotic_order','benzodiazepine_order','mood_stabilizer_order'}]].any(axis=None))
    row['active_nonbenz_psych_order_at_icu']=int(active[['antidepressant_order','antipsychotic_order','mood_stabilizer_order']].any(axis=None))
    features.append(row)
features=pd.DataFrame(features)
enhanced=cohort.merge(features,on='hadm_id',how='left',validate='one_to_one')
feature_cols=[c for c in features if c!='hadm_id']
enhanced[feature_cols]=enhanced[feature_cols].fillna(0)
enhanced['mh_treatment_phenotype']=np.select([
    enhanced.mh_any.eq(1)&enhanced.active_nonbenz_psych_order_at_icu.eq(1),
    enhanced.mh_any.eq(1)&enhanced.active_nonbenz_psych_order_at_icu.eq(0),
    enhanced.mh_any.eq(0)&enhanced.active_nonbenz_psych_order_at_icu.eq(1),
],['diagnosis + active order','diagnosis only','active order only'],default='neither')
enhanced.to_csv(ROOT/'analytic_cohort_medication_order_enhanced.csv',index=False)

incident=enhanced[enhanced.incident_abd_risk.eq(1)]
phenotype=incident.groupby('mh_treatment_phenotype').agg(n=('subject_id','size'),events=('late_abd','sum')).reset_index()
phenotype['event_rate']=phenotype.events/phenotype.n
phenotype.to_csv(ROOT/'mental_health_treatment_phenotypes.csv',index=False)

def fisher(feature):
    tab=pd.crosstab(incident[feature],incident.late_abd).reindex(index=[0,1],columns=[0,1],fill_value=0)
    odds,p=fisher_exact(tab.to_numpy())
    return {'feature':feature,'table':tab.to_numpy().tolist(),'odds_ratio':float(odds),'p':float(p)}

def pipe(cols):
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),cols)])
    return Pipeline([('prep',prep),('model',LogisticRegression(C=.1,penalty='l2',solver='liblinear',max_iter=2000,random_state=SEED))])

def cv(frame,cols):
    frame=frame.reset_index(drop=True); X=frame[cols]; y=frame.late_abd.astype(int).to_numpy()
    split=RepeatedStratifiedKFold(n_splits=5,n_repeats=20,random_state=SEED)
    s=np.zeros(len(y)); n=np.zeros(len(y))
    for tr,te in split.split(X,y):
        m=clone(pipe(cols)); m.fit(X.iloc[tr],y[tr]); s[te]+=m.predict_proba(X.iloc[te])[:,1]; n[te]+=1
    p=s/n
    point={'auroc':roc_auc_score(y,p),'auprc':average_precision_score(y,p),'brier':brier_score_loss(y,p)}
    boots={k:[] for k in point}
    for _ in range(N_BOOT):
        ix=RNG.integers(0,len(y),len(y))
        if len(np.unique(y[ix]))<2: continue
        boots['auroc'].append(roc_auc_score(y[ix],p[ix])); boots['auprc'].append(average_precision_score(y[ix],p[ix])); boots['brier'].append(brier_score_loss(y[ix],p[ix]))
    return {'n':len(y),'events':int(y.sum()),**{k:float(v) for k,v in point.items()},'intervals':{k:[float(x) for x in np.percentile(v,[2.5,97.5])] for k,v in boots.items()},'predictions':p}

model=dynamic.merge(enhanced[['subject_id','stay_id','procedure_confirmed']+feature_cols],on=['subject_id','stay_id'],how='left',validate='one_to_one')
base=['age','male','elixhauser_score','gcs_admission','other_neurological','direct_icu_admission','mh_any']
full=base+['pain_mean','log_mme','pain_slope_12h','log_mme_change_12h','sedative_event_n_24h','rass_slope_12h','gcs_slope_12h']
order_features=['active_opioid_order_at_icu','active_antidepressant_order_at_icu','active_antipsychotic_order_at_icu','active_benzodiazepine_order_at_icu','active_mood_stabilizer_order_at_icu','active_gabapentinoid_order_at_icu','active_order_n_at_icu']
frames={'original':model[model.incident_abd_risk.eq(1)],'procedure_confirmed':model[model.incident_abd_risk.eq(1)&model.procedure_confirmed.eq(1)]}
results={}; pred=[]
for cname,frame in frames.items():
    for mname,cols in [('baseline',base),('full_dynamic',full),('full_dynamic_orders',full+order_features)]:
        z=cv(frame,cols); probabilities=z.pop('predictions'); results[f'{cname}__{mname}']=z
        for sid,stay,y,p in zip(frame.subject_id,frame.stay_id,frame.late_abd,probabilities): pred.append({'cohort':cname,'model':mname,'subject_id':sid,'stay_id':stay,'late_abd':y,'predicted_probability':p})
pred=pd.DataFrame(pred); pred.to_csv(ROOT/'medication_order_prediction_probabilities.csv',index=False)

paired={}
for cname in frames:
    w=pred[pred.cohort.eq(cname)].pivot(index=['subject_id','stay_id','late_abd'],columns='model',values='predicted_probability').reset_index()
    y=w.late_abd.to_numpy(int); a=w.full_dynamic.to_numpy(); b=w.full_dynamic_orders.to_numpy()
    obs={'delta_auroc':roc_auc_score(y,b)-roc_auc_score(y,a),'delta_auprc':average_precision_score(y,b)-average_precision_score(y,a),'delta_brier':brier_score_loss(y,b)-brier_score_loss(y,a)}
    dist={k:[] for k in obs}
    for _ in range(N_BOOT):
        ix=RNG.integers(0,len(y),len(y))
        if len(np.unique(y[ix]))<2: continue
        dist['delta_auroc'].append(roc_auc_score(y[ix],b[ix])-roc_auc_score(y[ix],a[ix])); dist['delta_auprc'].append(average_precision_score(y[ix],b[ix])-average_precision_score(y[ix],a[ix])); dist['delta_brier'].append(brier_score_loss(y[ix],b[ix])-brier_score_loss(y[ix],a[ix]))
    paired[cname]={k:{'estimate':float(v),'ci':[float(x) for x in np.percentile(dist[k],[2.5,97.5])]} for k,v in obs.items()}

quality={
 'prescription_rows_matched':len(rx),'collapsed_order_rows':len(orders),
 'admissions_with_prescriptions':int(rx.hadm_id.nunique()),
 'poe_time_link_rate':float(rx.ordertime.notna().mean()),
 'timestamp_reversed_rows':int(rx.timestamp_reversed.sum()),
 'active_valid_orders':int(orders.active_order_valid.sum()),
 'coverage_active_any':int(enhanced.active_order_n_at_icu.gt(0).sum()),
 'active_class_coverage':{c:int(enhanced[c].sum()) for c in order_features[:-1]},
 'interpretation':'Hospital orders active and ordered by ICU entry; not confirmed outpatient use or administration.'
}
out={'quality':quality,'phenotypes':phenotype.to_dict('records'),'fisher':[fisher(x) for x in ['active_nonbenz_psych_order_at_icu','active_opioid_order_at_icu','active_gabapentinoid_order_at_icu']],'prediction':results,'paired_comparisons':paired}
(ROOT/'medication_order_results.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
