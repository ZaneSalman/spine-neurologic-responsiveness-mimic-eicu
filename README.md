# Early neurologic responsiveness after spine surgery

Reproducibility code for the manuscript:

> Early Glasgow Coma Scale and Later Delirium or Coma After Spine Surgery: How Much of the Signal Is Sedation?

**Correction in v1.1.0:** v1.0.0 used the lowest, not the first, first-day GCS for MIMIC-IV. See [CHANGELOG.md](CHANGELOG.md).

The study uses credentialed-access MIMIC-IV, MIMIC-IV-Note, and eICU Collaborative Research Database data distributed through PhysioNet. This repository contains analysis code and variable logic only. It does **not** contain patient-level data, clinical notes, identifiers, credentials, or restricted derived datasets.

## Study overview

The analysis evaluates whether Glasgow Coma Scale measurements during ICU hours 0–24 are associated with incident delirium or RASS-defined coma during hours 24–168 after spine surgery. It includes harmonized MIMIC-IV and eICU analyses, outcome-specific models, sedation and ventilation sensitivity analyses, clinical GCS categories, and exploratory first-to-last GCS trajectories.

## Data access

Researchers must independently obtain access through PhysioNet and comply with the applicable data-use agreements:

- MIMIC-IV versions 3.0/3.1
- MIMIC-IV-Note version 2.2
- eICU-CRD version 2.0

No restricted data may be uploaded to this repository or redistributed.

## Environment

Python 3.11 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set local source directories without placing paths or credentials in source code:

```bash
export MIMIC_DATA_DIR=/path/to/mimic/files
export EICU_DATA_DIR=/path/to/eicu/files
```

## Reproducing the manuscript GCS results

After the earlier extraction stages have written their intermediate files:

```bash
python scripts/make_first_gcs.py /path/to/analysis_folder
python scripts/first_gcs_manuscript_analysis.py /path/to/analysis_folder
python scripts/make_figure2.py first_gcs_manuscript_results.json
```

The first command writes `mimic_first_gcs.csv` (patient level; keep it local), which the two-database and limitation scripts also read, so copy the scripts into the analysis folder or run it there first. The second command prints aggregate results only.

## Analysis organization

The `scripts/` directory contains the auditable analysis stages:

1. Feasibility and cohort measurement audits
2. Value-level neurologic, pain, RASS, and delirium extraction
3. eMAR opioid extraction and morphine-milligram-equivalent summaries
4. Dynamic trajectory and prediction analyses
5. Procedure, ventilation, laboratory, and medication-context integration
6. Harmonized MIMIC-IV/eICU analyses
7. Outcome-specific delirium, coma, and composite models
8. Clinical GCS category and trajectory analyses
9. Sensitivity, missingness, surveillance-selection, and stability analyses
10. Manuscript figure generation

The scripts intentionally expect intermediate files created by earlier stages. File names are preserved to provide an audit trail matching the manuscript analysis. Because the source databases require credentialed access, this repository is not a one-command redistribution package.

## Key definitions

- Exposure window: ICU hours 0–24.
- Outcome window: ICU hours 24–168, ICU discharge, or death.
- Early neurologic responsiveness: first charted total GCS during hours 0–24 (all three components at the same time). The lowest total in the same window is a sensitivity analysis.
- `gcs_admission`: the lowest total in hours 0–24, despite its name.
- Delirium: positive structured assessment of acute cognitive dysfunction.
- Coma: observed RASS of −4 or −5.
- Composite: delirium or coma.
- Exploratory GCS groups: 15, 13–14, and ≤12.
- Exploratory decline: last minus first GCS ≤−2 during hours 0–24.

The clinical categories and decline threshold were selected post hoc for interpretability and were not optimized against the outcome.

## Reproducibility and privacy

- Do not commit `.csv`, `.csv.gz`, notes, cohort extracts, model predictions containing patient identifiers, or credentials.
- All patient-level analysis must occur in an environment authorized under the PhysioNet agreements.
- Aggregate results should be checked against the manuscript before release.
- MIMIC identifiers are deidentified but remain restricted data and are not public-domain identifiers.

## Citation

Please cite the final peer-reviewed article when available. The corrected software is release v1.1.0 of this repository:

> Salman Z, Zeitouny R, Salman S, Abdallah Y, Baki Z, Gerges C, Shatby A, Bhagat I, Tripuraneni A. Early Neurologic Responsiveness After Spine Surgery: MIMIC-IV and eICU Analysis Code. Version v1.1.0. 2026. https://github.com/ZaneSalman/spine-neurologic-responsiveness-mimic-eicu

The earlier, uncorrected release v1.0.0 is archived at https://doi.org/10.5281/zenodo.21841703 and is superseded.

## License

Code is released under the MIT License. The license applies only to repository code and does not alter the licenses or data-use requirements governing MIMIC-IV, MIMIC-IV-Note, or eICU-CRD.
