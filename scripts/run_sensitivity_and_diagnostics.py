import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / '.python_deps'))

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, chi2_contingency
import statsmodels.api as sm

df = pd.read_csv(HERE / 'analytic_cohort_value_level.csv')
df['pain_observed'] = df.pain_mean.notna().astype(int)
df['mh_sud'] = df[['alcohol_abuse', 'drug_abuse']].fillna(0).max(axis=1).astype(int)
df['high_mean_pain'] = (df.pain_mean >= 6).astype(float).where(df.pain_mean.notna())
df['high_max_pain'] = (df.pain_max >= 8).astype(float).where(df.pain_max.notna())

def binary_test(a, b):
    tab = pd.crosstab(a, b).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    odds, p = fisher_exact(tab.values)
    return {'table': tab.values.tolist(), 'or': float(odds), 'p': float(p)}

quality = {
    'pain_missingness_by_mh': binary_test(df.mh_any, 1 - df.pain_observed),
    'pain_observed_by_period': {},
}
for period, group in df.groupby('anchor_year_group', dropna=False):
    quality['pain_observed_by_period'][str(period)] = {
        'n': int(len(group)), 'observed_n': int(group.pain_observed.sum()),
        'pct': float(100 * group.pain_observed.mean()),
    }
period_tab = pd.crosstab(df.anchor_year_group, df.pain_observed)
period_test = chi2_contingency(period_tab)
quality['pain_period_chi_square'] = {
    'table': period_tab.values.tolist(), 'periods': [str(x) for x in period_tab.index],
    'chi2': float(period_test[0]), 'p': float(period_test[1]),
}

def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)

base = ['age', 'male', 'elixhauser_score', 'gcs_admission', 'other_neurological', 'direct_icu_admission']

def fit(name, outcome, risk, pain_var, exposure='mh_any', standardize_pain=False):
    cols = [outcome, risk, pain_var, exposure] + base
    x = df.loc[df[risk] == 1, cols].dropna().copy()
    for col in ['age', 'elixhauser_score', 'gcs_admission']:
        x[col + '_z'] = zscore(x[col])
    term = pain_var
    if standardize_pain:
        term = pain_var + '_z'
        x[term] = zscore(x[pain_var])
    predictors = [term, exposure, 'age_z', 'male', 'elixhauser_score_z', 'gcs_admission_z', 'other_neurological', 'direct_icu_admission']
    X = sm.add_constant(x[predictors], has_constant='add')
    model = sm.GLM(x[outcome], X, family=sm.families.Binomial()).fit(cov_type='HC3')
    ci = model.conf_int()
    pred = model.predict(X)
    ranks = pd.Series(pred).rank(method='average').to_numpy()
    y = x[outcome].to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    auc = float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan
    brier = float(np.mean((pred - y) ** 2))
    return [{
        'model': name, 'n': int(len(x)), 'events': int(y.sum()), 'term': q,
        'or': float(np.exp(model.params[q])), 'ci_low': float(np.exp(ci.loc[q, 0])),
        'ci_high': float(np.exp(ci.loc[q, 1])), 'p': float(model.pvalues[q]),
        'auc': auc, 'brier': brier, 'aic': float(model.aic),
    } for q in [term, exposure]]

rows = []
rows += fit('high_mean_pain_incident_abd', 'late_abd', 'incident_abd_risk', 'high_mean_pain')
rows += fit('high_max_pain_incident_abd', 'late_abd', 'incident_abd_risk', 'high_max_pain')
rows += fit('depression_adjusted_incident_abd', 'late_abd', 'incident_abd_risk', 'pain_mean', 'depression', True)
rows += fit('substance_adjusted_incident_abd', 'late_abd', 'incident_abd_risk', 'pain_mean', 'mh_sud', True)

complete = df.loc[df.incident_abd_risk == 1, ['late_abd', 'pain_mean', 'mh_any'] + base].dropna().copy()
for col in ['pain_mean', 'age', 'elixhauser_score', 'gcs_admission']:
    complete[col + '_z'] = zscore(complete[col])
predictors = ['pain_mean_z', 'mh_any', 'age_z', 'male', 'elixhauser_score_z', 'gcs_admission_z', 'other_neurological', 'direct_icu_admission']
rng = np.random.default_rng(13064)
boot = []
for _ in range(1000):
    sample = complete.iloc[rng.integers(0, len(complete), len(complete))]
    if sample.late_abd.nunique() < 2:
        continue
    try:
        model = sm.GLM(sample.late_abd, sm.add_constant(sample[predictors], has_constant='add'), family=sm.families.Binomial()).fit(maxiter=100, disp=0)
        boot.append([np.exp(model.params['pain_mean_z']), np.exp(model.params['mh_any'])])
    except Exception:
        pass
boot = np.asarray(boot)
bootstrap = {
    'successful_replicates': int(len(boot)),
    'pain_mean_or_median': float(np.median(boot[:, 0])),
    'pain_mean_or_ci': [float(x) for x in np.quantile(boot[:, 0], [.025, .975])],
    'mh_any_or_median': float(np.median(boot[:, 1])),
    'mh_any_or_ci': [float(x) for x in np.quantile(boot[:, 1], [.025, .975])],
}

pd.DataFrame(rows).to_csv(HERE / 'sensitivity_model_results.csv', index=False)
(HERE / 'quality_and_bootstrap.json').write_text(json.dumps({'quality': quality, 'bootstrap': bootstrap}, indent=2))
print(json.dumps({'quality': quality, 'bootstrap': bootstrap}, indent=2))
print(pd.DataFrame(rows).to_string(index=False))
