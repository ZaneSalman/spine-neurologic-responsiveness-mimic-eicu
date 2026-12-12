# Changelog

## v1.1.0 (2026-12-12)

### Correction
In v1.0.0 the MIMIC-IV exposure described as the "first" GCS was taken from the column `gcs_admission`, which holds the **lowest** total GCS in ICU hours 0–24. The eICU-CRD exposure was already the first total. MIMIC-IV now uses the first charted total GCS, so MIMIC-IV and pooled GCS estimates differ from those produced by v1.0.0. The lowest GCS is reported as a sensitivity analysis.

| Delirium or coma, adjusted OR per SD higher GCS | v1.0.0 | v1.1.0 |
|---|---|---|
| MIMIC-IV | 0.54 (0.41–0.72) | 0.69 (0.53–0.89) |
| Pooled | 0.58 (0.49–0.69) | 0.68 (0.59–0.78) |

### Added
- `scripts/make_first_gcs.py`: first, lowest and last total GCS from the charted components.
- `scripts/first_gcs_manuscript_analysis.py`: the GCS results reported in the manuscript and supplement, including sedation-stratified risks, added discrimination, and a sensitivity analysis excluding stays with no assessment after hour 24.
- `scripts/make_figure2.py`: the manuscript's Figure 2, drawn from the aggregate results.

### Changed
- `two_database_harmonized_analysis.py`, `two_database_delirium_coma_analysis.py` and `address_remaining_limitations.py` use the first GCS.

### Unchanged
Other scripts still use `gcs_admission` (lowest first-24-hour total) as a covariate.
