# Heart Disease Prediction — Multi-Model Classification
**Project Ref:** PRCP-1016-HeartDieseasePred · DataMites AI Capstone 02  
**Domain:** Clinical ML · Binary Classification · Healthcare AI  
**Client:** Hospital (anonymized)  
**Models:** Logistic Regression · Decision Tree · Random Forest · Gradient Boosting

---

## Project Summary

Built a machine learning pipeline to predict heart disease presence from 13 clinical features using 180 patient records. Four classification models were compared, with **Gradient Boosting** selected for production due to achieving perfect recall (1.0) — critical in a clinical setting where a missed heart disease diagnosis is more dangerous than a false alarm.

---

## Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Gradient Boosting | **88.89%** | 80.00% | **100.00%** | **88.89%** | 90.31% |
| Logistic Regression | 86.11% | 76.19% | **100.00%** | 86.49% | **93.75%** |
| Random Forest | 86.11% | 78.95% | 93.75% | 85.71% | 91.41% |
| Decision Tree | 72.22% | 66.67% | 75.00% | 70.59% | 72.50% |

> **Best Model: Gradient Boosting** — highest accuracy (88.89%) and F1-Score (88.89%) with perfect recall. In clinical diagnosis, recall = 1.0 means **zero missed heart disease cases** on the test set.

---

## Dataset

- **Source:** DataMites Clinical Dataset (PRCP-1016-HeartDieseasePred.zip)
- **Files:** `values.csv` (13 clinical features) + `labels.csv` (target variable) merged on `patient_id`
- **Records:** 180 patients
- **Features:** 13 (9 categorical, 4 numerical)
- **Target:** `heart_disease_present` — 0 = No disease (100 patients), 1 = Disease (80 patients)
- **Class Balance:** 55.6% negative / 44.4% positive — mild imbalance
- **Missing Values:** None

---

## Features

| Feature | Type | Clinical Meaning |
|---------|------|-----------------|
| `age` | Numerical | Patient age |
| `sex` | Categorical | 0=Female, 1=Male |
| `chest_pain_type` | Categorical | 1–4 (Type 4 = asymptomatic, highest risk) |
| `resting_blood_pressure` | Numerical | mmHg at rest |
| `serum_cholesterol_mg_per_dl` | Numerical | Total cholesterol |
| `fasting_blood_sugar_gt_120_mg_per_dl` | Categorical | Fasting glucose >120 mg/dL |
| `resting_ekg_results` | Categorical | ECG result categories |
| `max_heart_rate_achieved` | Numerical | Peak heart rate during stress test |
| `exercise_induced_angina` | Categorical | Chest pain during exercise |
| `oldpeak_eq_st_depression` | Numerical | ST depression (ECG metric) |
| `slope_of_peak_exercise_st_segment` | Categorical | ST slope during peak exercise |
| `num_major_vessels` | Categorical | Vessels colored by fluoroscopy (0–3) |
| `thal` | Categorical | Thalassemia type: normal / reversible_defect / fixed_defect |

---

## Pipeline

```
Raw ZIP (values.csv + labels.csv)
     ↓
Extract & Load → Merge on patient_id (180 rows × 15 cols)
     ↓
Type Casting → 8 categorical columns to 'category' dtype
              + 'thal' (object) to 'category'
     ↓
EDA
  • No missing values, no duplicates
  • Target distribution: 100 no disease / 80 disease
  • Categorical counts: thal (normal=98, reversible=74, fixed=8)
  • Correlation matrix: numerical features
     ↓
Preprocessing
  • One-Hot Encoding (pd.get_dummies, drop_first=True) → 20 features
  • StandardScaler on numerical columns
  • Train/Test Split: 80/20 = 144 train / 36 test (stratified)
     ↓
Model Training: LR · DT · RF · Gradient Boosting
     ↓
Evaluation: Accuracy · Precision · Recall · F1 · ROC-AUC
     ↓
Best Model: Gradient Boosting → Feature Importance
```

---

## Feature Importance (Gradient Boosting)

| Rank | Feature | Importance Score |
|------|---------|-----------------|
| 1 | `thal_normal` | 0.1964 |
| 2 | `max_heart_rate_achieved` | 0.1360 |
| 3 | `chest_pain_type_4` | 0.1334 |
| 4 | `oldpeak_eq_st_depression` | 0.1048 |
| 5 | `age` | 0.0950 |
| 6 | `resting_blood_pressure` | 0.0795 |
| 7 | `thal_reversible_defect` | 0.0543 |
| 8 | `serum_cholesterol_mg_per_dl` | 0.0536 |

---

## Clinical Recommendations for the Hospital

1. **ECG-based screening priority** — `thal_normal`, `oldpeak_eq_st_depression`, and `max_heart_rate_achieved` are the top three predictors; implement systematic stress ECG screening for at-risk populations
2. **Asymptomatic chest pain (Type 4) is high-risk** — counter-intuitively, patients with no chest pain sensation had the highest disease association; do not rule out disease in asymptomatic presentations
3. **Age-targeted programs** — `age` is the 5th strongest predictor; cardiovascular screening should intensify after age 45
4. **Integrate ML into clinical workflow** — deploy Gradient Boosting as a decision-support tool to flag high-risk patients for immediate cardiologist review
5. **Blood pressure and cholesterol management** — resting BP (#6) and cholesterol (#8) remain modifiable risk factors; reinforce lifestyle counseling

---

## Why Gradient Boosting Over Logistic Regression

Both models achieved **Recall = 1.0** (zero missed cases), but:
- Gradient Boosting: Accuracy 88.89%, Precision 80.00%, F1 88.89%  
- Logistic Regression: Accuracy 86.11%, Precision 76.19%, F1 86.49%

Gradient Boosting's higher precision means fewer false alarms, reducing unnecessary patient anxiety and costly follow-up testing while maintaining the same safety guarantee.

---

## Challenges & Solutions

| Challenge | Solution |
|-----------|----------|
| Categorical features stored as int64 | Explicitly cast 8 columns + 'thal' to `category` dtype |
| Merging two files (values + labels) | Left join on `patient_id`; verified 180 rows retained |
| Small dataset (180 records) | Stratified 80/20 split preserved class ratios in both sets |
| Decision Tree overfitting | Confirmed by low 72.22% accuracy vs 86–89% for ensemble models |

---

## Technologies

`Python` · `Pandas` · `scikit-learn` · `Matplotlib` · `Seaborn` · `NumPy`

---

## Files

| File | Description |
|------|-------------|
| `heart_disease_capstone_02.ipynb` | Full pipeline notebook |

---

*Project completed as part of the DataMites Certified AI Expert Programme.*  
*Author: Reema Hussain Mohamed Sulthan · PharmD · AI Expert (IABAC)*
