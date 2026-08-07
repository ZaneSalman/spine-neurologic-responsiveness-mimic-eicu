import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw'
COHORT = HERE.parent / 'spine_cohort.csv'
OUT = HERE / 'feasibility_results.json'

required = ['chartevents.csv.gz','d_items.csv.gz','inputevents.csv.gz']
missing = [f for f in required if not (RAW/f).exists()]
if missing:
    raise SystemExit('Missing required local files: ' + ', '.join(missing))

cohort = pd.read_csv(COHORT, usecols=['subject_id','hadm_id','stay_id','intime','outtime','depression','psychoses','alcohol_abuse','drug_abuse'])
cohort['intime'] = pd.to_datetime(cohort['intime'], errors='coerce')
cohort = cohort.sort_values(['subject_id','intime']).drop_duplicates('subject_id', keep='first')
cohort['window_end'] = cohort['intime'] + pd.Timedelta(hours=48)
cohort['mh_any'] = cohort[['depression','psychoses','alcohol_abuse','drug_abuse']].fillna(0).max(axis=1).astype(int)
stay_ids = set(cohort.stay_id.dropna().astype(int))

items = pd.read_csv(RAW/'d_items.csv.gz')
items['search'] = items['label'].fillna('').str.lower()
patterns = {
    # Restrict feasibility to fields that can encode pain intensity. Do not match
    # the broad Pain/Sedation category or qualitative care-plan fields.
    'pain': r'^(pain level|pain level response|pain level response-b|pain \(0-10\))$',
    'delirium': r'cam.?icu|delirium',
    'rass': r'richmond|\brass\b',
    'gcs': r'glasgow|\bgcs\b',
    'opioid': r'morphine|fentanyl|hydromorphone|oxycodone|hydrocodone|methadone|codeine|tramadol|meperidine',
    'sedative': r'propofol|dexmedetomidine|midazolam|lorazepam|diazepam|ketamine',
}
item_sets = {}
discovery = {}
for domain, pat in patterns.items():
    hit = items[items.search.str.contains(pat, regex=True, na=False)].copy()
    item_sets[domain] = set(hit.itemid.astype(int))
    discovery[domain] = hit[['itemid','label','category','unitname']].fillna('').to_dict('records')

def scan(path, usecols, wanted_items, time_col, chunksize=1_000_000):
    per_stay = {}
    rows = 0
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False):
        chunk = chunk[chunk.stay_id.isin(stay_ids) & chunk.itemid.isin(wanted_items)]
        if chunk.empty:
            continue
        chunk[time_col] = pd.to_datetime(chunk[time_col], errors='coerce')
        chunk = chunk.merge(cohort[['stay_id','intime','window_end']], on='stay_id', how='inner')
        chunk = chunk[(chunk[time_col] >= chunk.intime) & (chunk[time_col] <= chunk.window_end)]
        rows += len(chunk)
        for sid, n in chunk.groupby('stay_id').size().items(): per_stay[int(sid)] = per_stay.get(int(sid),0) + int(n)
    return rows, per_stay

chart_domains = ['pain','delirium','rass','gcs']
coverage = {domain: {'rows': 0, 'stays': set()} for domain in chart_domains}
all_chart_items = set().union(*(item_sets[domain] for domain in chart_domains))
for chunk in pd.read_csv(
    RAW/'chartevents.csv.gz',
    usecols=['stay_id','itemid','charttime','value','valuenum'],
    chunksize=1_000_000,
    low_memory=False,
):
    chunk = chunk[chunk.stay_id.isin(stay_ids) & chunk.itemid.isin(all_chart_items)]
    if chunk.empty:
        continue
    chunk['charttime'] = pd.to_datetime(chunk['charttime'], errors='coerce')
    chunk = chunk.merge(cohort[['stay_id','intime','window_end']], on='stay_id', how='inner')
    chunk = chunk[(chunk.charttime >= chunk.intime) & (chunk.charttime <= chunk.window_end)]
    for domain in chart_domains:
        domain_chunk = chunk[chunk.itemid.isin(item_sets[domain])]
        if domain_chunk.empty:
            continue
        coverage[domain]['rows'] += int(len(domain_chunk))
        coverage[domain]['stays'].update(domain_chunk.stay_id.astype(int).unique())

for domain in chart_domains:
    patients = len(coverage[domain].pop('stays'))
    coverage[domain].update({'patients': patients, 'pct': 100*patients/len(cohort)})

med_items = item_sets['opioid'] | item_sets['sedative']
rows, per_stay = scan(RAW/'inputevents.csv.gz', ['stay_id','itemid','starttime','amount','amountuom','rate','rateuom'], med_items, 'starttime')
coverage['opioid_or_sedative_inputevents'] = {'rows': rows, 'patients': len(per_stay), 'pct': 100*len(per_stay)/len(cohort)}

result = {
    'cohort_n': len(cohort),
    'mh_any_n': int(cohort.mh_any.sum()),
    'discovered_items': discovery,
    'coverage_first_48h': coverage,
    'gate_status': {
        'pain_70pct': coverage['pain']['pct'] >= 70,
        'medication_70pct': coverage['opioid_or_sedative_inputevents']['pct'] >= 70,
        'brain_function_observation_70pct': max(coverage['delirium']['pct'], coverage['rass']['pct'], coverage['gcs']['pct']) >= 70,
    },
    'note': 'Event counts and MME conversion require value-level and unit-level validation after this coverage audit.'
}
OUT.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
