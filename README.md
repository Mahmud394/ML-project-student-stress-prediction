# Explainable Machine Learning for Predicting Student Stress Levels

An end-to-end, explainable ML project built on the [Student Stress Factors](https://www.kaggle.com/datasets/samyakb/student-stress-factors) survey dataset, for an undergraduate Machine Learning course.

---

## 1. The Real-Life Problem

Student stress is a widespread issue linked to declining academic performance, poor mental health, and burnout. If a simple survey (sleep, headaches, academic performance, study load, extracurricular activity) could flag elevated stress early, academic counselors and institutions could offer support before a crisis — benefiting **students** (earlier support), **counselors/advisors** (a data-driven triage tool), and **institutions** (better-targeted wellness programs).

**Machine Learning's role:** instead of a fixed rule ("high study load = high stress"), ML can learn how *combinations* of the 5 survey answers relate to self-reported stress, and SHAP can explain *why* each prediction was made — important for a sensitive, human-facing use case.

**Problem statement:** given 5 ordinal survey responses, predict a student's self-reported stress level (1–5) and explain the prediction.

---

## 2. The Dataset — What We Actually Found

| Property | Value |
|---|---|
| Raw rows | 520 |
| **Unique rows** | **104** (⚠️ see below) |
| Columns | 6 (5 features + 1 target) |
| Feature type | Ordinal, Likert-scale (all integers 1–5) |
| Target | `stress_level` (1=low → 5=high), **5-class classification** |
| Missing values | None |

**Features:**
- `sleep_quality` — self-rated sleep quality
- `headache_frequency` — headaches per week
- `academic_performance` — self-rated academic performance
- `study_load` — self-rated study workload
- `extracurricular_frequency` — extracurricular activity frequency per week

### ⚠️ Critical data-quality finding

The raw 520-row file is **only 104 unique survey responses, each duplicated exactly 5 times**. We discovered this during inspection (Notebook 01) and confirmed it causes real data leakage (Notebook 03): splitting the *raw* 520 rows into train/test let **every single test row's exact combination also appear in training**, inflating apparent accuracy to ~94–95% through memorization, not learning.

**We fixed this by deduplicating before splitting.** All modeling, evaluation, and SHAP results in this project are computed honestly on the **104 unique rows** (83 train / 21 test). This is reported transparently rather than hidden, per the project's "do not fabricate results" requirement — and it's arguably the single most important academic lesson of this project.

---

## 3. Project Structure

```
student-stress-ml/
├── dataset/
│   ├── Student_Stress_Factors_raw.csv        # original file, untouched
│   └── Student_Stress_Factors_clean.csv      # renamed columns only, no value changes
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_feature_selection.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_model_evaluation.ipynb
│   └── 07_shap_explainability.ipynb
├── models/
│   ├── best_model.joblib          # final trained model (loaded by the app, never retrained live)
│   ├── scaler.joblib
│   ├── metadata.json
│   ├── model_comparison.csv
│   ├── shap_feature_importance.csv
│   └── X_train.csv / X_test.csv / y_train.csv / y_test.csv
├── app/
│   └── app.py                     # Streamlit app
├── visualizations/                # all 14 required PNG plots
├── requirements.txt
└── README.md
```

Notebooks are numbered and meant to be run **in order** — each one loads the previous notebook's saved output from `models/` or `dataset/`, so you can re-run any single notebook without re-running all of them from scratch (except 01→02→03 must run once first to create the needed files).

---

## 4. Setup & Execution

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the notebooks in order (via Jupyter or VS Code)
jupyter notebook notebooks/

# 4. Launch the Streamlit app (after running all notebooks at least once)
streamlit run app/app.py
```

The app has 4 pages (sidebar navigation): **Home**, **Prediction**, **Explainability**, **Model Performance**. It loads `models/best_model.joblib` and `models/scaler.joblib` — it never retrains on the fly.

---

## 5. Feature Selection Summary

Three independent methods (correlation, Random Forest importance, SelectKBest F-test) all agree `study_load` is the most informative feature, with `sleep_quality` next. No feature was dropped: the dataset only has 5 features to begin with, none are redundant (no strong inter-feature correlation), and none scored low enough across all three methods to justify removal.

---

## 6. Model Comparison (honest, post-deduplication results)

6 algorithms were trained with `GridSearchCV` + 5-fold stratified cross-validation, then evaluated once on the same untouched 21-row test set (see `models/model_comparison.csv` for exact numbers and `notebooks/06_model_evaluation.ipynb` for full classification reports).

| Rank | Model | Test Accuracy | Test F1 (macro) |
|---|---|---|---|
| 1 | **SVM** (best) | ~38% | ~0.37 |
| 2 | Logistic Regression | ~33% | ~0.34 |
| 3 | XGBoost | ~33% | ~0.33 |
| 4 | Random Forest | ~33% | ~0.32 |
| 5 | Decision Tree | ~29% | ~0.24 |
| 6 | KNN | ~29% | ~0.20 |

**How to read this:** random guessing on a balanced 5-class problem scores ~20%, so ~38% is a real, if modest, signal — not a strong one. The best model's macro-average ROC-AUC is ~0.62, showing some ability to rank/separate stress levels even where top-1 accuracy is limited. This is an expected, honest result for a dataset with only 104 unique rows and the strongest feature correlating at only r≈0.39 with the target — **not** a sign of a bug, and it's a more trustworthy number than the inflated ~94% that the un-deduplicated data would have produced.

---

## 7. Explainability (SHAP)

The best model (SVM) isn't tree-based, so `shap.KernelExplainer` is used (works with any model's `predict_proba`, feasible here given the small dataset). See `notebooks/07_shap_explainability.ipynb` and `visualizations/11–14_*.png` for:
- **Global feature importance** (mean |SHAP value|)
- **Summary (bar) and beeswarm plots** for the "high stress" class
- **A waterfall plot** explaining one individual student's prediction

**Global vs. local interpretability:** global plots show which features the model relies on *overall* (useful for institutional policy); the waterfall plot shows why the model made *one specific* prediction (useful for a counselor discussing one student's case).

---

## 8. How the Complete System Works (End-to-End)

1. **Data understanding & cleaning** (`01`) loads the raw survey file, verifies its real structure, and renames columns for clarity.
2. **EDA** (`02`) explores distributions and relationships visually and numerically.
3. **Preprocessing** (`03`) discovers and fixes the duplicate-row leakage issue, then creates a stratified train/test split and a fitted `StandardScaler`.
4. **Feature selection** (`04`) confirms all 5 features are worth keeping.
5. **Model training** (`05`) tunes 6 algorithms with cross-validation on the training set only.
6. **Model evaluation** (`06`) scores every tuned model once on the same held-out test set, picks the best (SVM), and saves it.
7. **SHAP explainability** (`07`) explains the saved best model's predictions globally and locally.
8. **The Streamlit app** (`app/app.py`) loads the saved model, scaler, and metadata to let a user enter survey answers, see a prediction, see SHAP explanations, and review model performance — all without ever retraining.

---

## 9. Limitations (be upfront about these with your instructor)

- Only 104 truly unique survey responses — a very small dataset for 5-class classification.
- Modest predictive accuracy (~38%) reflects weak-to-moderate real correlation between these 5 features and stress, not a modeling error.
- The original Kaggle file's duplication (5x) appears to be a data-collection or publishing artifact, not something this project can fix — only something it must evaluate around correctly.
#   M L - p r o j e c t - s t u d e n t - s t r e s s - p r e d i c t i o n 
 
 