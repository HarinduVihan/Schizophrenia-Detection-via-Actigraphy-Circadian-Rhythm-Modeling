# Schizophrenia Detection via Actigraphy & Circadian Rhythm Modeling

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange.svg)](https://scikit-learn.org/)
[![License: Academic](https://img.shields.io/badge/License-Academic%20%2F%20Research-green.svg)]()

An end-to-end machine learning and clinical decision-support pipeline that classifies schizophrenia from passive wrist-worn actigraphy telemetry (**1.55M+ minute-level motor activity records** across **54 subjects** from the OBF-Psychiatric dataset).

Rather than relying on raw movement counts—which fluctuate due to environment and lifestyle—this pipeline extracts **non-parametric circadian rhythm biomarkers** (**Interdaily Stability ($IS$)**, **Intradaily Variability ($IV$)**, **Relative Amplitude ($RA$)**, **$M10$**, and **$L5$**) to isolate rest–activity fragmentation, motor suppression, and sleep–wake disruption.

---

## Table of Contents
- [Problem & Clinical Motivation](#problem--clinical-motivation)
- [Key Results & Dual-Tiered Architecture](#key-results--dual-tiered-architecture)
- [Repository Structure](#repository-structure)
- [Methodology & Feature Engineering](#methodology--feature-engineering)
- [Exploratory Insights & Statistical Separation](#exploratory-insights--statistical-separation)
- [Clinical Governance, Risks & Limitations](#clinical-governance-risks--limitations)
- [Quickstart & Installation](#quickstart--installation)
- [Future Roadmap](#future-roadmap)
- [References](#references)

---

## Problem & Clinical Motivation

Schizophrenia affects approximately **1 in 233 people** globally and is typically diagnosed through specialist clinical interviews and subjective symptom-rating scales—creating bottlenecks and treatment delays. However, schizophrenia strongly co-occurs with objective disturbances in circadian timing and sleep–wake architecture.

By leveraging minute-level wrist actigraphy data captured by standard consumer or clinical wearables, this project demonstrates how lightweight, interpretable machine learning models can serve as continuous early-warning and clinical triage tools.

---

## Key Results & Dual-Tiered Architecture

Because wearable telemetry exhibits high within-subject autocorrelation at hourly intervals but constrained sample size at the patient level ($N = 54$), models were evaluated across two granularities using strict, leakage-free validation:

| Granularity | Validation Strategy | Architecture | Accuracy | Balanced Acc | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Hourly Level** ($25,890$ hrs) | 5-Fold `GroupKFold` (by person) | **Random Forest** | **89.5%** | **88.6%** | **0.841** | **0.961** |
| **Hourly Baseline** ($25,890$ hrs) | 5-Fold `GroupKFold` (by person) | Logistic Regression ($L2$) | 83.6% | 84.7% | 0.773 | 0.916 |
| **Person Level** ($54$ subjects) | Leave-One-Person-Out (`LOOCV`) | **Logistic Regression ($L2$)** | **90.7%** | **90.8%** | **0.889** | **0.943** |
| **Person Baseline** ($54$ subjects) | Leave-One-Person-Out (`LOOCV`) | Random Forest | 90.7% | 89.3% | 0.878 | 0.930 |
| **Majority Baseline** | Predict Control | Uninformative Baseline | 65.6% | 50.0% | 0.000 | 0.500 |

### Why the Ranking Reverses (Bias–Variance Trade-off)
* **At Hourly Resolution ($25,890$ records):** **Random Forest** (`n_estimators=400`, `min_samples_leaf=5`) outperforms Logistic Regression (`AUC 0.961` vs. `0.916`). Its non-linear decision trees capture hour-of-day interactions (e.g., distinguishing high movement at 2:00 PM vs. 2:00 AM) and achieve **0.88 precision**, minimizing false alarms.
* **At Subject Resolution ($N = 54$):** Regularized **Logistic Regression** outperforms Random Forest (`LOOCV AUC 0.943` vs. `0.930`). On a 54-subject cohort, flexible tree ensembles begin to overfit fold-specific variations, whereas an $L2$-regularized linear boundary generalizes cleanly—achieving **90.7% subject-level accuracy using only 9 core circadian features**.

### Recommended Deployment Strategy
```text
[ Wearable Telemetry ] ──> [ Feature Engine ] ──┬──> Tier 1: Random Forest (Hourly Screening | High Precision)
                                                └──> Tier 2: Logistic Regression (Patient Triage | Interpretable Coefficients)
```
1. **Tier 1 — Continuous Hourly Screening (`Random Forest`):** Operates passively on streaming actigraphy data to flag anomalous activity windows while suppressing false alerts.
2. **Tier 2 — Individual Diagnostic Triage (`L2 Logistic Regression`):** Used during clinical assessments, allowing psychiatrists to inspect standardized log-odds coefficients and see exactly which circadian metrics ($IS, IV, M10, L5$) drove a risk flag.
3. **Nocturnal Early-Warning Weighting:** Night-time mean activity (`night_mean`) and intradaily variability (`iv`) exhibit the largest effect separation and should be weighted most heavily in automated relapse-monitoring alerts.

---

## Repository Structure

```text
Schizophrenia-Detection-via-Actigraphy-Circadian-Rhythm-Modeling/
├── OBF-Psychiatric/
│   ├── OBF-Psychiatric Dataset/
│   │   ├── control/                  # 32 healthy control subject CSVs (1,019,990 minute records)
│   │   ├── schizophrenia/            # 22 schizophrenia patient CSVs (535,028 minute records)
│   │   ├── adhd/                     # Additional dataset cohort (for future platform expansion)
│   │   ├── depression/               # Additional dataset cohort (for future platform expansion)
│   │   ├── clinical/                 # Clinical metadata files
│   │   └── README.txt                # Original dataset documentation
│   ├── DSCW.ipynb                    # Primary end-to-end data cleaning, feature engineering, EDA & modeling notebook
│   ├── activity_pipeline.py          # Modular feature extraction and ML pipeline script
│   ├── activity_advanced.py          # Extended circadian rhythm & statistical evaluation utilities
│   ├── eda_obf_corr.png              # Engineered feature correlation matrix
│   ├── eda_obf_overview.png          # Dataset class & distribution overview
│   ├── eda_obf_rhythm.png            # 24-hour rest-activity circadian profiles
│   └── eda_obf_rhythm_features.png   # Subject-level circadian biomarker distributions
├── COBSCCOMP252P-041 DS CW.pdf       # Complete technical coursework report & clinical evaluation
├── COBSCCOMP252P-041 DS CW.docx      # Editable technical report document
└── README.md                         # Project documentation
```

---

## Methodology & Feature Engineering

### 1. Data Ingestion & Cleaning
* **Source Cohort:** Concatenated 54 subject files from the `OBF-Psychiatric` dataset (**1,555,018 minute-level records**: 22 Schizophrenia / 32 Control).
* **Quality Filtering:** Dropped records with missing timestamps/activity values, impossible negative counts (`activity < 0`), and duplicate `(person, timestamp)` pairs. Removed 360 corrupted rows (0.02%), retaining **1,554,658 clean minute records (99.98%)**. Genuine high-activity spikes were preserved as clinically meaningful behavioral events.

### 2. Multi-Granularity Feature Engineering
Raw minute-level streams were transformed into three hierarchical feature layers and merged into an enriched modeling table (**25,890 rows $\times$ 23 columns**):

* **Hourly Activity Statistics (`25,890` complete hours with $\ge 50$ minutes):**
  * `mean`, `std`, `min`, `max`, `median`, `q25`, `q75`, and `pct_zero` (percentage of zero-movement minutes per hour as a stillness/sleep proxy).
  * Temporal context variables: `hour_of_day` (0–23) and `weekday` (0–6).
* **Day-Level Rhythm Features (`1,129` person-days with $\ge 5$ hours of data):**
  * **$L5$:** Mean activity during the 5 least-active consecutive hours (resting trough).
  * **$M10$:** Mean activity during the 10 most-active consecutive hours (daytime active peak).
  * **Relative Amplitude ($RA$):** Day–night contrast ratio:
    $$RA = \frac{M10 - L5}{M10 + L5}$$
  * `day_mean` (07:00–23:00), `night_mean` (23:00–07:00), and `longest_zero_run` (longest continuous streak of zero-activity minutes).
* **Person-Level Non-Parametric Circadian Biomarkers (`54` subjects, following Van Someren et al., 1999):**
  * **Interdaily Stability ($IS$):** Measures day-to-day regularity and synchronization of the 24-hour rest–activity rhythm with external zeitgebers.
  * **Intradaily Variability ($IV$):** Measures rhythm fragmentation—the frequency and extent of transitions between rest and activity within a 24-hour cycle.

### 3. Leakage-Free Preprocessing & Validation
* **Pipeline Isolation:** All preprocessing (`StandardScaler` on continuous features, `OneHotEncoder` on `hour_of_day` and `weekday`) is encapsulated inside `scikit-learn` `ColumnTransformer` and `Pipeline` objects so statistical parameters are computed strictly on training folds.
* **Imbalance Handling:** Configured `class_weight="balanced"` across both Logistic Regression and Random Forest to prevent bias toward the majority Control class (65.6%).
* **Group-Aware Splitting:** Applied 5-fold `GroupKFold` grouped by `person` at the hourly level (preventing records from the same individual from leaking across train/test splits) and Leave-One-Person-Out Cross-Validation (`LOOCV`) at the subject level.

---

## Exploratory Insights & Statistical Separation

Effect-size analysis (Cohen's $d$) across subject-level features confirms strong behavioral separation between Control and Schizophrenia cohorts:

| Feature | Control Mean | Schizophrenia Mean | Cohen's $d$ | Behavioral Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **`iv` (Intradaily Variability)** | 0.430 | 0.595 | **-1.497** | Higher rhythm fragmentation in schizophrenia |
| **`night_mean`** | 76.509 | 32.569 | **1.296** | Altered nocturnal movement profile |
| **`m10`** | 429.454 | 255.987 | **1.250** | Marked daytime motor suppression |
| **`mean`** | 208.766 | 131.885 | **1.044** | Lower overall daily activity volume |
| **`is` (Interdaily Stability)** | 4.035 | 2.497 | **0.978** | Reduced day-to-day routine stability |
| **`day_mean`** | 274.258 | 180.505 | **0.938** | Reduced daytime peak movement |
| **`pct_zero`** | 38.097% | 50.169% | **-0.819** | Increased stationary/inactive minutes |

> **Methodological Note on Relative Amplitude ($RA$):** Because both daytime peak ($M10$) and nocturnal trough ($L5$) decrease simultaneously in schizophrenia, the ratio $RA = (M10 - L5)/(M10 + L5)$ can counterintuitively appear higher in patients than in controls. Retaining absolute volume features ($M10$, $L5$, `night_mean`) alongside $RA$ prevents ratio-normalization artifacts from misleading the classifier.

---

## Clinical Governance, Risks & Limitations

* **Decision Support Only (Not Autonomous Diagnosis):** These models classify behavioral movement patterns, not underlying psychiatric pathology. Automated flags must strictly trigger professional psychiatric evaluation—never autonomous diagnosis.
* **Sample Size & Generalizability:** Results derive from $N = 54$ subjects; cross-validated AUCs carry wide confidence intervals and require replication on larger, multi-site demographic cohorts before clinical deployment.
* **Privacy & Regulatory Compliance:** Continuous passive activity telemetry is sensitive health data and requires explicit patient consent, encryption, and compliance with healthcare data regulations (e.g., HIPAA / GDPR).
* **Operating Threshold Calibration:** Decision thresholds should be governed by clinical triage capacity (balancing false-positive alarm fatigue against false-negative missed deterioration) rather than default `0.50` cutoffs.

---

## Quickstart & Installation

### Prerequisites
* Python 3.11+ (single-machine memory is sufficient; the full 2.95M-row dataset fits comfortably in RAM without distributed frameworks like Spark).

### Setup & Execution
```bash
# 1. Clone the repository
git clone https://github.com/HarinduVihan/Schizophrenia-Detection-via-Actigraphy-Circadian-Rhythm-Modeling.git
cd Schizophrenia-Detection-via-Actigraphy-Circadian-Rhythm-Modeling

# 2. Create and activate a virtual environment (optional)
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 3. Install required dependencies
pip install pandas numpy scikit-learn matplotlib seaborn jupyter

# 4. Run the pipeline script or open the Jupyter Notebook
python OBF-Psychiatric/activity_pipeline.py
# OR
jupyter notebook OBF-Psychiatric/DSCW.ipynb
```

---

## Future Roadmap

1. **Multi-Site Cohort Replication:** Validate the feature-engineering pipeline across larger, multi-center actigraphy cohorts to tighten AUC confidence intervals.
2. **Longitudinal Relapse Monitoring:** Evaluate within-patient trajectories of $IS$ and $IV$ over time to test whether sudden rhythm destabilization predicts acute symptom relapse.
3. **Multi-Disorder Psychiatric Platform:** Extend the exact circadian biomarker pipeline to the **Major Depressive Disorder (MDD)** and **ADHD** cohorts included in the `OBF-Psychiatric` dataset to build a unified differential digital-biomarker screening engine.

---

## References

1. **Garcia-Ceja, E., Stautland, A., Riegler, M.A., Halvorsen, P., Hinojosa, S., Ochoa-Ruiz, G., et al. (2025).** *OBF-Psychiatric, a motor activity dataset of patients diagnosed with major depression, schizophrenia, and ADHD.* Scientific Data, 12, 32. [DOI: 10.1038/s41597-025-04384-3](https://doi.org/10.1038/s41597-025-04384-3) | [Zenodo](https://zenodo.org/records/13754984)
2. **Van Someren, E.J.W., Swaab, D.F., Colenda, C.C., Cohen, W., McCall, W.V., & Rosenquist, P.B. (1999).** *Actigraphic monitoring of sleep and circadian rhythms: nonparametric methods for activity analysis.* Biological Psychiatry, 45(8), 1073–1083. [DOI: 10.1016/S0006-3223(98)00179-3](https://doi.org/10.1016/S0006-3223(98)00179-3)
3. **Wulff, K., Dijk, D.J., Middleton, B., Foster, R.G., & Joyce, E.M. (2012).** *Sleep and circadian rhythm disruption in schizophrenia.* British Journal of Psychiatry, 200(4), 308–316. [DOI: 10.1192/bjp.bp.111.096321](https://doi.org/10.1192/bjp.bp.111.096321)

---

**Author:** Harindu Vihan Jayaratne (`A.H.V.M. Jayaratne`)  
**Program:** BSc (Hons) in Computing — Coventry University / National Institute of Business Management (NIBM)