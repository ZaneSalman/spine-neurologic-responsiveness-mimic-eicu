from pathlib import Path
import os
import json
import pandas as pd

ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ['MIMIC_DATA_DIR'])
cohort=pd.read_csv(ROOT/'analytic_cohort_labs_output_enhanced.csv',usecols=['subject_id','hadm_id','stay_id','intime'])
hadm=set(cohort.hadm_id); subjects=set(cohort.subject_id)

def filt(path,key,vals,usecols=None,chunksize=600_000):
    out=[]; total=0
    for c in pd.read_csv(path,chunksize=chunksize,usecols=usecols,low_memory=False):
        total+=len(c); x=c[c[key].isin(vals)]
        if len(x): out.append(x)
    return pd.concat(out,ignore_index=True),total

rx,rx_total=filt(SOURCE/'prescriptions.csv.gz','hadm_id',hadm)
ph,ph_total=filt(SOURCE/'pharmacy.csv.gz','hadm_id',hadm)
poe,poe_total=filt(SOURCE/'poe.csv.gz','hadm_id',hadm)
poe_ids=set(poe.poe_id.dropna())
details,det_total=filt(SOURCE/'poe_detail.csv.gz','poe_id',poe_ids)

for df,name in [(rx,'prescriptions'),(ph,'pharmacy'),(poe,'poe'),(details,'poe_detail')]:
    df.to_csv(ROOT/f'cohort_{name}.csv.gz',index=False,compression='gzip')

quality={
 'source_rows':{'prescriptions':rx_total,'pharmacy':ph_total,'poe':poe_total,'poe_detail':det_total},
 'matched_rows':{'prescriptions':len(rx),'pharmacy':len(ph),'poe':len(poe),'poe_detail':len(details)},
 'coverage_admissions':{'prescriptions':int(rx.hadm_id.nunique()),'pharmacy':int(ph.hadm_id.nunique()),'poe':int(poe.hadm_id.nunique())},
 'coverage_subjects_poe_detail':int(details.subject_id.nunique()),
 'prescription_unique_pharmacy_id_rate':float(rx.pharmacy_id.nunique()/len(rx)),
 'pharmacy_unique_pharmacy_id_rate':float(ph.pharmacy_id.nunique()/len(ph)),
 'rx_pharmacy_id_link_rate':float(rx.pharmacy_id.isin(set(ph.pharmacy_id)).mean()),
 'poe_prescription_link_rate':float(rx.poe_id.isin(poe_ids).mean()),
 'poe_detail_field_names':details.field_name.value_counts().head(50).to_dict(),
 'poe_order_types':poe.order_type.value_counts().head(30).to_dict(),
 'prescription_drugs':rx.drug.astype(str).str.strip().str.lower().value_counts().head(100).to_dict(),
}
(ROOT/'medication_order_profile.json').write_text(json.dumps(quality,indent=2))
print(json.dumps(quality,indent=2))
