"""
Streamlit app for the Explainable Student Stress Prediction project.
Loads the ALREADY-TRAINED model and preprocessing objects — it never retrains
on the fly, as required.

Run with:  streamlit run app/app.py   (from the project root)
"""
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap

st.set_page_config(page_title="Student Stress Predictor", page_icon="🎓", layout="wide")

MODELS_DIR = "models"
VIZ_DIR = "visualizations"

FEATURE_LABELS = {
    "sleep_quality": "Sleep Quality (1 = very poor, 5 = excellent)",
    "headache_frequency": "Headache Frequency per Week (1 = rarely, 5 = very often)",
    "academic_performance": "Academic Performance (1 = low, 5 = high)",
    "study_load": "Study Load (1 = light, 5 = very heavy)",
    "extracurricular_frequency": "Extracurricular Activity Frequency per Week (1 = rarely, 5 = very often)",
}


@st.cache_resource
def load_artifacts():
    model = joblib.load(f"{MODELS_DIR}/best_model.joblib")
    scaler = joblib.load(f"{MODELS_DIR}/scaler.joblib")
    with open(f"{MODELS_DIR}/metadata.json") as f:
        meta = json.load(f)
    comparison = pd.read_csv(f"{MODELS_DIR}/model_comparison.csv")
    shap_importance = pd.read_csv(f"{MODELS_DIR}/shap_feature_importance.csv", index_col=0)
    X_train = pd.read_csv(f"{MODELS_DIR}/X_train.csv")
    return model, scaler, meta, comparison, shap_importance, X_train


model, scaler, meta, comparison, shap_importance, X_train = load_artifacts()
FEATURES = meta["features"]

page = st.sidebar.radio("Navigate", ["Home", "Prediction", "Explainability", "Model Performance"])

# ============================================================================
# HOME PAGE
# ============================================================================
if page == "Home":
    st.title("🎓 Explainable ML for Predicting Student Stress Levels")
    st.markdown("""
    ### Project Description
    This project uses survey-based data (sleep quality, headaches, academic
    performance, study load, and extracurricular activity) to predict a
    student's **stress level on a 1–5 scale**, and uses **SHAP** to explain
    *why* the model made each prediction.

    ### Problem Statement
    Student stress is a widespread issue linked to poor academic performance,
    declining mental health, and burnout. Early, data-driven identification of
    at-risk students could let counselors and institutions intervene sooner.
    This app demonstrates a transparent, explainable approach rather than a
    "black box" prediction.

    ### ⚠️ Important Honesty Note About This Dataset
    While building this project, we discovered the raw dataset's 520 rows are
    actually only **104 unique survey responses, each duplicated 5 times**.
    After removing duplicates and evaluating honestly, the best model (SVM)
    reaches about **{:.0%} test accuracy** on 5-class prediction — modest, and
    expected, since this is a very small dataset with weak linear correlations
    (the strongest feature, study load, correlates at only r ≈ 0.39 with
    stress). This app is an educational demonstration of the full explainable
    ML workflow, not a clinically validated stress-prediction tool.
    """.format(meta["test_accuracy"]))

# ============================================================================
# PREDICTION PAGE
# ============================================================================
elif page == "Prediction":
    st.title("🔮 Predict Stress Level")
    st.write("Enter survey responses below (all on a 1–5 scale):")

    cols = st.columns(len(FEATURES))
    inputs = {}
    for col, feat in zip(cols, FEATURES):
        with col:
            inputs[feat] = st.slider(FEATURE_LABELS[feat], 1, 5, 3)

    if st.button("Predict Stress Level", type="primary"):
        X_input = pd.DataFrame([inputs])[FEATURES]
        X_model = pd.DataFrame(scaler.transform(X_input), columns=FEATURES) if meta["needs_scaling"] else X_input

        pred = model.predict(X_model)[0]
        pred_label = int(pred) + 1 if meta["is_xgboost"] else int(pred)
        proba = model.predict_proba(X_model)[0]

        st.success(f"### Predicted Stress Level: **{pred_label} / 5**")

        proba_df = pd.DataFrame({"Stress Level": meta["classes"], "Probability": proba})
        st.bar_chart(proba_df.set_index("Stress Level"))
        st.caption("Class probabilities from the trained model (not a diagnosis — "
                   "an educational demonstration only).")

# ============================================================================
# EXPLAINABILITY PAGE
# ============================================================================
elif page == "Explainability":
    st.title("🧠 Model Explainability (SHAP)")
    st.markdown("""
    **SHAP (SHapley Additive exPlanations)** assigns each feature a
    contribution value for a given prediction, based on game-theoretic
    Shapley values. It tells us two things:
    - **Global interpretability**: which features matter most *overall*, across
      all students (shown below).
    - **Local interpretability**: why the model made *one specific* prediction
      for *one specific* student (see the waterfall plot in the notebook /
      visualizations folder, or recompute live below).
    """)

    st.subheader("Global Feature Importance (mean |SHAP value|)")
    st.bar_chart(shap_importance)

    st.subheader("SHAP Summary & Beeswarm Plots")
    c1, c2 = st.columns(2)
    with c1:
        st.image(f"{VIZ_DIR}/12_shap_summary_bar.png", caption="SHAP Summary (bar)")
    with c2:
        st.image(f"{VIZ_DIR}/13_shap_beeswarm.png", caption="SHAP Beeswarm")

    st.subheader("Individual Prediction Explanation")
    st.image(f"{VIZ_DIR}/14_shap_waterfall.png",
              caption="Waterfall plot for one test student: red bars push the "
                      "predicted stress level up, blue bars push it down.")

# ============================================================================
# MODEL PERFORMANCE PAGE
# ============================================================================
elif page == "Model Performance":
    st.title("📊 Model Performance")

    st.subheader("Model Comparison (honest evaluation on de-duplicated data)")
    st.dataframe(comparison, use_container_width=True)

    best_row = comparison.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Model", meta["best_model_name"])
    c2.metric("Test Accuracy", f"{meta['test_accuracy']:.1%}")
    c3.metric("Test F1 (macro)", f"{meta['test_f1_macro']:.3f}")
    c4.metric("Macro AUC", f"{meta['macro_auc']:.3f}")

    st.subheader("Confusion Matrix")
    st.image(f"{VIZ_DIR}/09_confusion_matrix.png")

    st.subheader("ROC Curve (One-vs-Rest, multiclass)")
    st.image(f"{VIZ_DIR}/10_roc_auc_curve.png")

    st.subheader("Model Comparison Chart")
    st.image(f"{VIZ_DIR}/08_model_comparison.png")
