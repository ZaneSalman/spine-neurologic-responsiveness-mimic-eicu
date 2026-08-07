from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw'
cohort = pd.read_csv(HERE.parent / 'spine_cohort.csv')
cohort['intime'] = pd.to_datetime(cohort.intime, errors='coerce')
cohort = cohort.sort_values(['subject_id','intime']).drop_duplicates('subject_id')
cohort['window_end'] = cohort.intime + pd.Timedelta(hours=48)
hadms = set(cohort.hadm_id.astype(int))

emar_cols = ['subject_id','hadm_id','emar_id','emar_seq','pharmacy_id','charttime','medication','event_txt']
parts=[]
for chunk in pd.read_csv(RAW/'emar.csv.gz', usecols=emar_cols, chunksize=1_000_000, low_memory=False):
    chunk=chunk[chunk.hadm_id.isin(hadms)]
    if chunk.empty: continue
    chunk['charttime']=pd.to_datetime(chunk.charttime,errors='coerce')
    chunk=chunk.merge(cohort[['hadm_id','stay_id','intime','window_end']],on='hadm_id',how='inner',validate='many_to_one')
    chunk=chunk[(chunk.charttime>=chunk.intime)&(chunk.charttime<=chunk.window_end)]
    if not chunk.empty: parts.append(chunk[emar_cols+['stay_id','intime']])
emar=pd.concat(parts,ignore_index=True)
emar['hours_from_icu']=(emar.charttime-emar.intime)/pd.Timedelta(hours=1)
emar.to_csv(HERE/'cohort_emar_48h.csv.gz',index=False,compression='gzip')

ids=set(emar.emar_id.dropna())
detail_cols=['subject_id','emar_id','emar_seq','parent_field_ordinal','administration_type','complete_dose_not_given','dose_due','dose_due_unit','dose_given','dose_given_unit','product_amount_given','product_unit','product_code','product_description','infusion_rate','infusion_rate_unit','route']
details=[]
for chunk in pd.read_csv(RAW/'emar_detail.csv.gz',usecols=detail_cols,chunksize=1_000_000,low_memory=False):
    chunk=chunk[chunk.emar_id.isin(ids)]
    if not chunk.empty: details.append(chunk)
detail=pd.concat(details,ignore_index=True) if details else pd.DataFrame(columns=detail_cols)
detail.to_csv(HERE/'cohort_emar_detail_48h.csv.gz',index=False,compression='gzip')
print({'emar_rows':len(emar),'emar_ids':emar.emar_id.nunique(),'patients':emar.subject_id.nunique(),'detail_rows':len(detail),'detail_ids':detail.emar_id.nunique()})
