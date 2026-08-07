from pathlib import Path
import os
import json
import pandas as pd

ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ['EICU_DATA_DIR'])

patient=pd.read_csv(SOURCE/'patient.csv.gz',low_memory=False)
diagnosis=pd.read_csv(SOURCE/'diagnosis.csv.gz',usecols=['patientunitstayid','diagnosisoffset','diagnosisstring','icd9code'],low_memory=False)

# High-specificity primary definition available natively in eICU.
primary_mask=diagnosis.diagnosisstring.fillna('').str.startswith('neurologic|post-neurosurgery|post spinal surgery',na=False)
primary_ids=set(diagnosis.loc[primary_mask,'patientunitstayid'])
# Broader sensitivity definition for surgically repaired spine fracture.
fracture_mask=diagnosis.diagnosisstring.fillna('').str.contains(r'orthopedic surgery\|s/p surgical repair of fracture\|spine',case=False,regex=True)
broader_ids=primary_ids|set(diagnosis.loc[fracture_mask,'patientunitstayid'])

cohort=patient[patient.patientunitstayid.isin(primary_ids)].copy()
cohort['age_numeric']=pd.to_numeric(cohort.age.replace({'> 89':'90'}),errors='coerce')
cohort=cohort[cohort.age_numeric.ge(18)]
# One index ICU stay per deidentified patient, preferring lowest visit number.
cohort=cohort.sort_values(['uniquepid','unitvisitnumber','patientunitstayid']).drop_duplicates('uniquepid')
ids=set(cohort.patientunitstayid)
cohort.to_csv(ROOT/'eicu_candidate_spine_cohort.csv',index=False)

keyword=r'pain|glasgow|\bgcs\b|richmond|\brass\b|\brass score\b|\brass scale\b|\brass sedation\b|\brass agitation\b|\brass-sedation\b|\brass/agitation\b|\brass sedation-agitation\b|\brass agitation-sedation\b|\brass sedation scale\b|\brass agitation scale\b|\brass score scale\b|\brass scale score\b|\brass-sedation score\b|\brass agitation score\b|\brass sedation score\b|\brass sedation/agitation\b|\brass agitation/sedation\b|\brass level\b|\brass assessment\b|\brass value\b|\brass result\b|\brass total\b|\brass total score\b|\brass total value\b|\brass total result\b|\brass total assessment\b|rass|cam[- ]?icu|deliri|confus|coma|orientation|sedation score'

def extract(path,usecols,textcols,outname,chunksize=1_000_000):
    frames=[]; total=matched=cohort_rows=0
    for c in pd.read_csv(path,usecols=usecols,chunksize=chunksize,low_memory=False):
        total+=len(c); c=c[c.patientunitstayid.isin(ids)]; cohort_rows+=len(c)
        if c.empty: continue
        m=pd.Series(False,index=c.index)
        for col in textcols: m|=c[col].fillna('').astype(str).str.contains(keyword,case=False,regex=True)
        x=c[m]; matched+=len(x)
        if len(x): frames.append(x)
    out=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=usecols)
    out.to_csv(ROOT/outname,index=False,compression='gzip')
    return out,{'source_rows':total,'cohort_rows':cohort_rows,'candidate_rows':matched,'candidate_stays':int(out.patientunitstayid.nunique())}

chart,chartq=extract(SOURCE/'nurseCharting.csv.gz',
 ['nursingchartid','patientunitstayid','nursingchartoffset','nursingchartentryoffset','nursingchartcelltypecat','nursingchartcelltypevallabel','nursingchartcelltypevalname','nursingchartvalue'],
 ['nursingchartcelltypecat','nursingchartcelltypevallabel','nursingchartcelltypevalname','nursingchartvalue'],'eicu_spine_nursechart_candidates.csv.gz')
assess,assessq=extract(SOURCE/'nurseAssessment.csv.gz',
 ['nurseassessid','patientunitstayid','nurseassessoffset','nurseassessentryoffset','cellattributepath','celllabel','cellattribute','cellattributevalue'],
 ['cellattributepath','celllabel','cellattribute','cellattributevalue'],'eicu_spine_nurseassessment_candidates.csv.gz',500_000)

def top(df,cols,n=100):
    return {c:df[c].fillna('').astype(str).value_counts().head(n).to_dict() for c in cols}

quality={
 'patient_rows':len(patient),'patient_unique_stays':int(patient.patientunitstayid.nunique()),
 'diagnosis_rows':len(diagnosis),'diagnosis_unique_id_rate':float(diagnosis.diagnosisid.nunique()/len(diagnosis)) if 'diagnosisid' in diagnosis else None,
 'primary_post_spinal_stays_all_ages':len(primary_ids),'broader_spine_surgical_stays_all_ages':len(broader_ids),
 'adult_index_primary_cohort':len(cohort),'adult_index_primary_patients':int(cohort.uniquepid.nunique()),
 'hospitals':int(cohort.hospitalid.nunique()),
 'nurseCharting':chartq,'nurseAssessment':assessq,
 'chart_top':top(chart,['nursingchartcelltypecat','nursingchartcelltypevallabel','nursingchartcelltypevalname']),
 'assessment_top':top(assess,['celllabel','cellattribute','cellattributevalue']),
}
(ROOT/'eicu_feasibility_results.json').write_text(json.dumps(quality,indent=2))
print(json.dumps({k:v for k,v in quality.items() if k not in {'chart_top','assessment_top'}},indent=2))
