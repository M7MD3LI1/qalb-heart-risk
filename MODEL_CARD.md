# Model Card — Qalb Heart Disease Risk Model

> **This model is an educational project. It is not medical advice, not a
> diagnostic tool, and must not be used for clinical decisions, screening,
> triage, or self-assessment.** Anyone concerned about heart disease should
> consult a qualified medical professional.

## Model details

- **Author:** Muhammad Ali
- **Type:** Logistic regression inside a scikit-learn pipeline
  (median/most-frequent imputation, standard scaling for numeric features,
  one-hot encoding for categorical features), wrapped in
  `CalibratedClassifierCV` with sigmoid (Platt) calibration, cv=5.
- **Output:** Estimated probability (0–1) that heart disease is present,
  plus an illustrative risk band (`low` < 0.20, `moderate` < 0.50,
  `high` ≥ 0.50). The bands are arbitrary demo thresholds, not clinical
  cut-offs.
- **Inputs:** 13 clinical features (age, sex, chest pain type, resting
  blood pressure, cholesterol, fasting blood sugar, resting ECG, max heart
  rate, exercise-induced angina, ST depression, ST slope, fluoroscopy
  vessel count, thalassemia code). Inputs are validated against plausible
  ranges; invalid values are rejected.

## Intended use

- Learning and portfolio demonstration: preprocessing pipelines, model
  comparison, probability calibration, and feature-importance analysis on a
  small, well-known clinical dataset.
- **Out of scope:** diagnosis, screening, risk stratification of real
  patients, insurance or employment decisions, and any use where the output
  could affect a person's care or opportunities.

## Training data

- UCI Machine Learning Repository, *Heart Disease* (Cleveland processed
  file), CC BY 4.0. 303 patients; target binarised as 0 (no disease) vs
  >0 (disease present, 45.9% positive). Missing values (`?`, 6 cells)
  imputed inside the pipeline.
- Split: stratified 80/20 — 242 train / 61 held-out test, seed 42.
  Model selection by stratified 5-fold CV ROC-AUC on the training split.

## Metrics (held-out test, n=61)

Accuracy 0.8852 · Precision 0.8387 · Recall 0.9286 · F1 0.8814 ·
ROC-AUC 0.9675 · Brier 0.0848 (0.0797 before calibration — calibration did
not improve Brier on this small set). Confusion matrix: TN 28, FP 5,
FN 2, TP 26. See `metrics.json` for the full record.

## Limitations

- **Small, old, single-centre data.** 303 patients from the Cleveland
  Clinic collected decades ago. Demographics, measurement devices, and
  treatment patterns have changed; performance on any modern population is
  unknown and likely worse.
- **Wide uncertainty.** With 61 test patients, every metric has a large
  confidence interval. The headline ROC-AUC should not be quoted as a
  precise measure of quality.
- **Binary simplification.** Collapsing severity grades 1–4 into one class
  hides clinically important distinctions.
- **No subgroup evaluation.** The dataset is too small to measure
  performance by sex or age group reliably, so differential performance
  across groups is uncharacterised.
- **Correlation, not causation.** Feature importance reflects predictive
  contribution in this dataset, not causal or clinical significance.

## Ethical notes

- A false negative (missed disease) and a false positive (unnecessary
  anxiety and testing) carry very different human costs; the default 0.5
  threshold in this demo reflects no clinical cost analysis.
- Because the training population is narrow, applying this model to people
  unlike the Cleveland cohort risks systematically misleading outputs for
  under-represented groups.
- The probability output can look authoritative. The CLI prints a
  disclaimer with every prediction for exactly this reason.
