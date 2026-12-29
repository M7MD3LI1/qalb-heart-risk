# Qalb — Heart Disease Risk Estimation

أهلاً، أنا محمد علي. مشروع «قلب» هو نموذج تعلّم آلي لتقدير احتمالية الإصابة
بمرض القلب اعتماداً على بيانات سريرية من مجموعة بيانات كليفلاند الشهيرة
(UCI Heart Disease). ركّزت في المشروع على ثلاث نقاط: معالجة القيم المفقودة
داخل خط معالجة واحد (Pipeline) حتى لا يحدث تسريب للبيانات، ومعايرة
الاحتمالات (Calibration) حتى يكون الرقم الذي يخرجه النموذج ذا معنى،
وتفسير أهمية الخصائص بأسلوب Permutation Importance. المشروع تعليمي
بالكامل وليس أداة تشخيص طبية.

> **Disclaimer:** This is an educational machine-learning project. It is
> **not medical advice and not a diagnostic tool**. Do not use it to make
> health decisions.

## Dataset

- **Source:** UCI Machine Learning Repository, *Heart Disease* dataset —
  the processed Cleveland file (`processed.cleveland.data`), downloaded at
  runtime from the UCI archive into the gitignored `data/` directory.
- **License:** CC BY 4.0 (UCI Machine Learning Repository terms).
- **Size:** 303 patients, 13 clinical features + target. The original
  dataset has 76 attributes; the processed Cleveland file keeps the 14
  commonly used ones.
- **Target:** the original `num` column grades disease severity 0–4. I
  binarise it as **0 = no disease, >0 = disease present** (positive rate
  45.9%), which is the standard formulation for this dataset.
- **Missing values:** encoded as `?` in the raw file (6 cells total, in
  `ca` and `thal`). They are converted to `NaN` and imputed inside the
  pipeline, never before the train/test split.

Features: `age`, `sex`, `cp` (chest pain type), `trestbps` (resting blood
pressure), `chol` (cholesterol), `fbs` (fasting blood sugar), `restecg`,
`thalach` (max heart rate), `exang` (exercise-induced angina), `oldpeak`
(ST depression), `slope`, `ca` (major vessels coloured by fluoroscopy),
`thal` (thalassemia code).

## Preprocessing

A single scikit-learn `Pipeline` with a `ColumnTransformer`, fitted only on
training data:

- Numeric (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`): median
  imputation → standard scaling.
- Categorical (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`,
  `thal`): most-frequent imputation → one-hot encoding
  (`handle_unknown="ignore"`).

## Model

Two candidates were compared with stratified 5-fold cross-validation
(ROC-AUC) on the training split (242 rows; 61 held out for final testing):

| Model | CV ROC-AUC (mean ± std) |
|---|---|
| Logistic Regression | 0.9025 ± 0.0144 |
| Random Forest (400 trees) | 0.8982 ± 0.0317 |

Logistic regression won narrowly and was selected — it is also easier to
calibrate and explain at this sample size. Probabilities are calibrated
with `CalibratedClassifierCV` using **sigmoid (Platt) calibration**: with
only ~240 training rows, isotonic regression has too many free parameters
and tends to overfit, while the two-parameter sigmoid is much more stable.

Honest note on calibration: on the 61-row held-out set the Brier score was
0.0797 before calibration and 0.0848 after — calibration did **not** improve
the Brier score on this small test set. I kept it because cross-validated
Platt scaling gives better-behaved probabilities in expectation, but with
61 test rows the difference is well within noise either way.

## Results (held-out test set, 61 patients)

| Metric | Value |
|---|---|
| Accuracy | 0.8852 |
| Precision | 0.8387 |
| Recall | 0.9286 |
| F1 | 0.8814 |
| ROC-AUC | 0.9675 |
| Brier score | 0.0848 |

Confusion matrix (threshold 0.5), also in `confusion_matrix.csv`:

|  | Predicted 0 | Predicted 1 |
|---|---|---|
| **Actual 0** | 28 | 5 |
| **Actual 1** | 2 | 26 |

With only 303 rows total, treat these numbers as indicative, not precise:
a handful of patients changing sides would move accuracy by several points.
Full machine-readable results are in `metrics.json`.

### Feature importance

Permutation importance (ROC-AUC drop, 20 repeats) measured on the held-out
set — full table in `feature_importance.csv`. The strongest signals:

| Feature | Importance (mean ± std) |
|---|---|
| `ca` (vessels coloured by fluoroscopy) | 0.0638 ± 0.0176 |
| `cp` (chest pain type) | 0.0460 ± 0.0137 |
| `oldpeak` (ST depression) | 0.0173 ± 0.0059 |
| `slope` | 0.0107 ± 0.0079 |
| `exang` | 0.0077 ± 0.0054 |

This matches clinical intuition: fluoroscopy vessel count and chest-pain
type carry most of the signal. `age` and `chol` rank surprisingly low once
the other variables are known — a reminder that permutation importance
measures marginal contribution, not causal relevance.

## Setup and usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download the data, train, calibrate, and write metrics.json + CSV reports.
# The trained model is saved to artifacts/model.pkl (gitignored).
python -m qalb train

# Score one patient (all 13 features, validated against plausible ranges)
python -m qalb predict --age 63 --sex 1 --cp 1 --trestbps 145 --chol 233 \
  --fbs 1 --restecg 2 --thalach 150 --exang 0 --oldpeak 2.3 --slope 3 \
  --ca 0 --thal 6
```

Output for the sample above:

```json
{
  "risk_probability": 0.2445,
  "risk_band": "moderate"
}
```

Risk bands are illustrative only: `low` < 0.20, `moderate` < 0.50,
`high` ≥ 0.50. Out-of-range or invalid categorical codes are rejected with
an error instead of silently producing a number.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover `?` parsing and target binarisation, preprocessing with missing
values, input validation (out-of-range and bad categorical codes), and the
prediction output contract.

## Limitations

- Only 303 patients from a single centre (Cleveland Clinic, 1980s data);
  the model will not generalise reliably to modern or different populations.
- Binarising severity 0–4 into 0/1 discards clinical nuance.
- Calibration could not be shown to help on a 61-row test set (see above).
- No fairness analysis across sex/age subgroups — the sample is too small
  for meaningful subgroup metrics, which itself is a limitation.
- See `MODEL_CARD.md` for intended use and ethical notes.

## Project layout

```
qalb/            data loading, training pipeline, prediction, CLI
scripts/         train.py convenience wrapper
tests/           unit tests
metrics.json     machine-readable results from the last training run
feature_importance.csv / confusion_matrix.csv
MODEL_CARD.md    intended use, limitations, ethical notes
```

— Muhammad Ali
