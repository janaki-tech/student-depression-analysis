"""Student Depression Analysis — polished Streamlit application.

Run with: streamlit run app.py

This UI expects the existing utils.py, trained model pipeline, dataset, and
metrics files used by the original project. It does not retrain or change the
underlying model unless the saved pipeline is missing (same behaviour as the
original application).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

import utils

# -----------------------------------------------------------------------------
# Page configuration and visual system
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Insights | ML Studio",
    page_icon="◎",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="whitegrid", context="notebook")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
      --ink: #17243b;
      --muted: #718096;
      --blue: #356df3;
      --blue2: #5c8cff;
      --teal: #16a995;
      --line: #e7edf5;
      --panel: #ffffff;
      --canvas: #f5f7fb;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(245,247,251,.88); }
    [data-testid="stSidebar"] { background: #101d35; border-right: 1px solid #263652; }
    [data-testid="stSidebar"] * { color: #e8eefb !important; }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] { color: white !important; }
    [data-testid="stSidebar"] hr { border-color: #2c3d5b; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; letter-spacing: -.035em; color: var(--ink); }
    h1 { font-weight: 800 !important; }
    h2, h3 { font-weight: 700 !important; }
    p, label, .stMarkdown { color: var(--ink); }
    [data-testid="stMetric"] {
      background: #fff; border: 1px solid var(--line); border-radius: 16px;
      padding: 16px 18px; box-shadow: 0 4px 18px rgba(23,36,59,.035);
    }
    [data-testid="stMetricLabel"] { color: #718096 !important; font-weight: 600; }
    [data-testid="stMetricValue"] { color: #17243b !important; font-family: 'Manrope', sans-serif; font-weight: 800; }
    [data-testid="stVerticalBlockBorderWrapper"] > div { border-color: var(--line) !important; border-radius: 18px !important; background: white; }
    .hero {
      padding: 28px 30px; border-radius: 22px; color: white;
      background: radial-gradient(circle at 85% 15%, rgba(110,156,255,.45), transparent 28%),
                  linear-gradient(115deg, #142747 0%, #1b3763 55%, #315fc0 100%);
      box-shadow: 0 12px 34px rgba(24,52,99,.16); margin-bottom: 22px;
    }
    .hero-kicker { color: #a9c5ff; text-transform: uppercase; letter-spacing: .16em; font-size: .72rem; font-weight: 700; }
    .hero h1 { color: white !important; font-size: clamp(1.8rem, 4vw, 2.8rem); margin: 8px 0 8px 0; }
    .hero p { color: #d8e4fb; max-width: 760px; margin-bottom: 0; font-size: 1rem; }
    .hero-chip { display: inline-block; border: 1px solid rgba(255,255,255,.24); color: #e9f0ff; background: rgba(255,255,255,.10); padding: 6px 11px; border-radius: 30px; font-size: .78rem; margin: 16px 7px 0 0; }
    .section-eyebrow { color: var(--blue); text-transform: uppercase; letter-spacing: .13em; font-size: .72rem; font-weight: 800; margin-bottom: 4px; }
    .section-note { color: var(--muted); font-size: .92rem; margin-top: -5px; }
    .mini-label { color: #718096; font-size: .76rem; font-weight: 700; text-transform: uppercase; letter-spacing: .09em; }
    .result-panel { padding: 22px; border-radius: 18px; border: 1px solid #dce7fb; background: linear-gradient(135deg,#f5f8ff,#ffffff); }
    .result-title { color: #718096; font-size: .78rem; text-transform: uppercase; letter-spacing: .1em; font-weight: 700; }
    .result-value { color: #1d3e79; font: 800 1.55rem 'Manrope', sans-serif; margin: 5px 0; }
    .notice { padding: 13px 16px; border-radius: 12px; background: #eef5ff; border: 1px solid #d9e7ff; color: #36527d; font-size: .88rem; }
    .disclaimer { padding: 14px 16px; border-radius: 12px; background: #fff8e9; border: 1px solid #f5e5bd; color: #765a22; font-size: .84rem; }
    div.stButton > button, div.stFormSubmitButton > button {
      border-radius: 11px; border: 0; font-weight: 700; min-height: 2.8rem;
      background: linear-gradient(110deg,#356df3,#5b83f5); color: white;
      box-shadow: 0 5px 13px rgba(53,109,243,.18);
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover { color: white; border: 0; background: #285bd6; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid var(--line); }
    .stTabs [data-baseweb="tab"] { background: transparent; border-radius: 9px 9px 0 0; padding: 12px 17px; color: #66758c; font-weight: 700; }
    .stTabs [aria-selected="true"] { color: var(--blue) !important; border-bottom: 3px solid var(--blue) !important; }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
    footer { visibility: hidden; }
    @media (max-width: 700px) {
      .block-container { padding: 1rem .8rem 2rem .8rem; }
      .hero { padding: 22px 19px; border-radius: 17px; }
      .hero h1 { font-size: 1.75rem; }
      .stTabs [data-baseweb="tab"] { padding: 9px 10px; font-size: .82rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

HEALTH_ORDER = ["Good", "Normal", "Abnormal", "Critical"]


# -----------------------------------------------------------------------------
# Cached project resources — keeps the original model and data workflow intact
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    return utils.load_data()


@st.cache_resource(show_spinner=False)
def get_pipeline():
    """Load the saved pipeline; train it once if the project has no saved model."""
    if not utils.MODEL_PATH.exists():
        with st.spinner("Saved model not found. Training the project pipeline…"):
            from train_model import train
            train()
    return utils.load_pipeline()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict[str, Any]:
    get_pipeline()
    return json.loads(utils.METRICS_PATH.read_text(encoding="utf-8"))


def explain_prediction(pipeline, row: pd.DataFrame, top_n: int = 7) -> pd.Series:
    """Show logistic-regression coefficient contributions for this input row."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    transformed = preprocessor.transform(row)
    transformed = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    feature_names = [name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]
    coefficients = classifier.coef_[0]
    if list(pipeline.classes_).index(utils.POSITIVE_LABEL) == 0:
        coefficients = -coefficients
    contributions = pd.Series(transformed[0] * coefficients, index=feature_names)
    contributions = contributions[contributions != 0]
    return contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(top_n)


def section_heading(kicker: str, title: str, note: str | None = None) -> None:
    st.markdown(f'<div class="section-eyebrow">{kicker}</div><h2 style="margin-top:0">{title}</h2>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<div class="section-note">{note}</div>', unsafe_allow_html=True)


def make_chart_theme(ax) -> None:
    ax.set_facecolor("#ffffff")
    ax.grid(axis="y", color="#edf1f7", linewidth=.8)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#e4eaf2")
    ax.tick_params(colors="#64748b", labelsize=9)
    ax.xaxis.label.set_color("#64748b")
    ax.yaxis.label.set_color("#64748b")


# -----------------------------------------------------------------------------
# Load project data
# -----------------------------------------------------------------------------
try:
    df = get_data()
except Exception as exc:
    st.error("The dataset could not be loaded. Check the paths and settings in utils.py.")
    st.exception(exc)
    st.stop()

required_columns = set(utils.FEATURE_COLS + [utils.TARGET])
missing_columns = required_columns.difference(df.columns)
if missing_columns:
    st.error(f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}")
    st.stop()

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div style='font-size:2rem;font-weight:800;color:white'>◎ ML STUDIO</div>", unsafe_allow_html=True)
    st.caption("STUDENT INSIGHTS / MACHINE LEARNING")
    st.markdown("---")
    st.markdown("**PROJECT SNAPSHOT**")
    st.metric("Dataset records", f"{len(df):,}")
    st.metric("Input features", f"{len(utils.FEATURE_COLS)}")
    st.markdown("---")
    st.markdown("**MODEL CONFIGURATION**")
    st.markdown("<div style='font-size:.9rem;line-height:1.9'>\n    <b>Algorithm</b> · Logistic Regression<br>\n    <b>Class balancing</b> · SMOTE<br>\n    <b>Interface</b> · Streamlit<br>\n    <b>Serialization</b> · Joblib</div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<div style='font-size:.78rem;color:#a9b9d3'>ACADEMIC MACHINE LEARNING PROJECT<br>Built by Janaki Kulkarni</div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Hero
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
      <div class="hero-kicker">Applied machine learning · Student insights</div>
      <h1>Student Depression Analysis</h1>
      <p>An interactive machine-learning workspace to explore student survey data,
      inspect model behaviour and generate predictions from a trained Logistic Regression pipeline.</p>
      <span class="hero-chip">● Logistic Regression</span>
      <span class="hero-chip">◈ SMOTE balancing</span>
      <span class="hero-chip">↗ Streamlit deployment</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top-level snapshot metrics
row_count = len(df)
feature_count = len(utils.FEATURE_COLS)
positive_rate = float((df[utils.TARGET] == utils.POSITIVE_LABEL).mean())
k1, k2, k3, k4 = st.columns(4)
k1.metric("Survey records", f"{row_count:,}", help="Number of records available in the project dataset.")
k2.metric("Model features", f"{feature_count}", help="Input features passed to the trained pipeline.")
k3.metric("Target classes", f"{df[utils.TARGET].nunique()}")
k4.metric("Positive class share", f"{positive_rate:.1%}", help="Share of dataset rows carrying the configured positive target label.")

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
tab_predict, tab_explore, tab_performance, tab_workflow = st.tabs(
    ["◉  Prediction Studio", "▦  Data Intelligence", "⌁  Model Performance", "⇢  ML Workflow"]
)

# -----------------------------------------------------------------------------
# Tab 1 — Prediction Studio
# -----------------------------------------------------------------------------
with tab_predict:
    section_heading("01 / INFERENCE", "Prediction Studio", "Enter the dataset features below to run an inference with the saved model pipeline.")
    st.markdown('<div class="notice">The model returns a dataset-based statistical prediction. It is intended for learning and demonstration, not for clinical assessment.</div>', unsafe_allow_html=True)
    cats = {column: sorted(df[column].dropna().unique().tolist()) for column in utils.CATEGORICAL_COLS}
    if "Health_condition" in cats:
        ordered_health = [value for value in HEALTH_ORDER if value in cats["Health_condition"]]
        cats["Health_condition"] = ordered_health + [value for value in cats["Health_condition"] if value not in ordered_health]
    labels = utils.LABELS

    with st.container(border=True):
        st.markdown("#### Student profile")
        st.caption("Complete the fields using values represented in the training dataset.")
        with st.form("student_prediction_form", clear_on_submit=False):
            col_a, col_b, col_c = st.columns(3, gap="large")
            with col_a:
                gender = st.selectbox(labels["Gender"], cats["Gender"])
                age = st.slider(labels["Age"], int(df["Age"].min()), int(df["Age"].max()), int(df["Age"].median()))
                family = st.selectbox(labels["Family_background"], cats["Family_background"])
                home = st.selectbox(labels["Home_division"], cats["Home_division"])
            with col_b:
                relationship = st.selectbox(labels["Relationship_status"], cats["Relationship_status"])
                marital = st.selectbox(labels["Marital_status"], cats["Marital_status"])
                living = st.selectbox(labels["Living_style"], cats["Living_style"])
                friends = st.selectbox(labels["friend_circle"], cats["friend_circle"])
            with col_c:
                semester = st.slider(labels["Current_semester"], int(df["Current_semester"].min()), int(df["Current_semester"].max()), int(df["Current_semester"].median()))
                cgpa = st.slider(labels["CGPA"], float(df["CGPA"].min()), float(df["CGPA"].max()), float(round(df["CGPA"].median(), 2)), step=0.01)
                health = st.selectbox(labels["Health_condition"], cats["Health_condition"])
                cost = st.number_input(labels["Cost_without_study"], min_value=0, max_value=max(1, int(df["Cost_without_study"].max() * 2)), value=int(df["Cost_without_study"].median()), step=500)
            submitted = st.form_submit_button("Run model prediction  →", type="primary", use_container_width=True)

    if submitted:
        try:
            pipeline = get_pipeline()
            input_row = pd.DataFrame([{
                "Gender": gender,
                "Age": age,
                "Family_background": family,
                "Relationship_status": relationship,
                "Marital_status": marital,
                "Living_style": living,
                "Current_semester": semester,
                "CGPA": cgpa,
                "friend_circle": friends,
                "Health_condition": health,
                "Cost_without_study": cost,
                "Home_division": home,
            }])[utils.FEATURE_COLS]
            positive_index = list(pipeline.classes_).index(utils.POSITIVE_LABEL)
            probability = float(pipeline.predict_proba(input_row)[0, positive_index])
            prediction = pipeline.predict(input_row)[0]
            is_positive = prediction == utils.POSITIVE_LABEL
            prediction_text = "Positive class predicted" if is_positive else "Negative class predicted"
            probability_text = f"{probability:.1%} model probability"

            st.markdown("### Inference result")
            with st.container(border=True):
                left, right = st.columns([1.2, 1], gap="large")
                with left:
                    st.markdown('<div class="mini-label">Predicted dataset class</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="result-value">{prediction_text}</div>', unsafe_allow_html=True)
                    st.write(f"Model output: **{prediction}**")
                    st.progress(min(max(probability, 0.0), 1.0), text=probability_text)
                    st.caption("Probability is the model's estimated probability for the configured positive target class; it is not an individual clinical risk score.")
                with right:
                    st.metric("Positive-class probability", f"{probability:.1%}")
                    st.metric("Predicted label", str(prediction))

            st.markdown("#### Input factors contributing to this model output")
            contributions = explain_prediction(pipeline, input_row)
            if not contributions.empty:
                fig, ax = plt.subplots(figsize=(9, max(3.2, len(contributions) * .43)))
                values = contributions.values[::-1]
                names = contributions.index[::-1]
                colors = ["#e16a76" if value > 0 else "#4b83dc" for value in values]
                ax.barh(names, values, color=colors, height=.62)
                ax.axvline(0, color="#8290a5", linewidth=1)
                ax.set_xlabel("Contribution to model log-odds (direction depends on target class)")
                make_chart_theme(ax)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            else:
                st.info("No non-zero feature contributions were available for this input.")
        except Exception as exc:
            st.error("Prediction could not be completed. Check that the saved pipeline matches the feature columns in utils.py.")
            st.exception(exc)

    st.markdown('<div class="disclaimer">Educational project only. This model is not a medical or mental-health diagnostic tool. A prediction must not be used to label, assess or make decisions about an individual student.</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Tab 2 — Data Intelligence
# -----------------------------------------------------------------------------
with tab_explore:
    section_heading("02 / EXPLORATION", "Data Intelligence", "Explore the dataset structure and inspect how individual features are distributed across target classes.")
    with st.container(border=True):
        st.markdown("#### Dataset preview")
        preview_a, preview_b, preview_c = st.columns(3)
        preview_a.metric("Rows", f"{len(df):,}")
        preview_b.metric("Input columns", str(len(utils.FEATURE_COLS)))
        preview_c.metric("Missing cells", f"{int(df[utils.FEATURE_COLS + [utils.TARGET]].isna().sum().sum()):,}")
        st.dataframe(df.head(12), use_container_width=True, hide_index=True)
        with st.expander("View dataset summary"):
            st.dataframe(df[utils.FEATURE_COLS].describe(include="all").T, use_container_width=True)

    st.markdown("#### Feature analysis")
    chart_left, chart_right = st.columns([1, 2], gap="large")
    with chart_left:
        feature = st.selectbox("Select a feature", utils.FEATURE_COLS, key="analysis_feature")
        st.markdown("<div class='notice'>Choose a feature to compare its distribution across the target classes.</div>", unsafe_allow_html=True)
    with chart_right:
        fig, ax = plt.subplots(figsize=(9, 4.2))
        if feature in utils.CATEGORICAL_COLS:
            order = HEALTH_ORDER if feature == "Health_condition" else None
            sns.countplot(data=df, x=feature, hue=utils.TARGET, order=order, ax=ax, palette=["#4c83dc", "#16a995"])
        else:
            sns.histplot(data=df, x=feature, hue=utils.TARGET, kde=True, ax=ax, element="step", palette=["#4c83dc", "#16a995"])
        ax.set_title(f"{labels[feature] if 'labels' in locals() else utils.LABELS[feature]} by target class", loc="left", fontsize=12, weight="bold", color="#17243b")
        ax.set_xlabel(utils.LABELS[feature])
        ax.set_ylabel("Student records")
        if feature in utils.CATEGORICAL_COLS:
            plt.xticks(rotation=25, ha="right")
        make_chart_theme(ax)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    if feature in utils.CATEGORICAL_COLS:
        st.markdown("#### Positive target share by category")
        rate = (df.groupby(feature, dropna=False)[utils.TARGET]
                  .apply(lambda values: (values == utils.POSITIVE_LABEL).mean())
                  .sort_values(ascending=False).rename("Positive target share"))
        rate_frame = rate.map(lambda value: f"{value:.1%}").rename_axis(feature).reset_index()
        st.dataframe(rate_frame, use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# Tab 3 — Model Performance
# -----------------------------------------------------------------------------
with tab_performance:
    section_heading("03 / VALIDATION", "Model Performance", "Evaluation results loaded from the project's saved metrics file.")
    try:
        metrics = get_metrics()
        report = metrics["report"]
        positive_label = utils.POSITIVE_LABEL
        st.markdown('<div class="notice">Metrics below describe the held-out test set recorded during model training. They are not a guarantee of performance on new populations.</div>', unsafe_allow_html=True)
        st.caption(f"Training records: {metrics['n_train']:,}  ·  Test records: {metrics['n_test']:,}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{report['accuracy']:.1%}")
        m2.metric("Precision", f"{report[positive_label]['precision']:.1%}")
        m3.metric("Recall", f"{report[positive_label]['recall']:.1%}")
        m4.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")

        left, right = st.columns(2, gap="large")
        with left:
            with st.container(border=True):
                st.markdown("#### Confusion matrix")
                confusion = np.asarray(metrics["confusion_matrix"])
                fig, ax = plt.subplots(figsize=(5.5, 4.1))
                sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", cbar=False,
                            xticklabels=metrics["classes"], yticklabels=metrics["classes"],
                            linewidths=1, linecolor="white", annot_kws={"size": 12, "weight": "bold"}, ax=ax)
                ax.set_xlabel("Predicted label")
                ax.set_ylabel("Actual label")
                make_chart_theme(ax)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
        with right:
            with st.container(border=True):
                st.markdown("#### Classification report")
                classification = pd.DataFrame(report).T.drop(index="accuracy", errors="ignore")
                if "support" in classification.columns:
                    classification["support"] = classification["support"].astype(int)
                st.dataframe(classification.round(3), use_container_width=True)
                st.caption("Precision, recall and F1-score are class-specific. Support is the number of true samples in each class.")

        with st.container(border=True):
            st.markdown("#### Most influential model coefficients")
            st.caption("Coefficient magnitude indicates model influence on the fitted log-odds; it does not establish causation.")
            coefficients = pd.Series(metrics["coefficients"], dtype=float)
            top = coefficients.reindex(coefficients.abs().sort_values(ascending=False).index).head(12)
            fig, ax = plt.subplots(figsize=(10, 4.8))
            vals = top.values[::-1]
            ax.barh(top.index[::-1], vals, color=["#e16a76" if value > 0 else "#4b83dc" for value in vals], height=.65)
            ax.axvline(0, color="#8290a5", linewidth=1)
            ax.set_xlabel("Logistic regression coefficient")
            make_chart_theme(ax)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
    except Exception as exc:
        st.error("Model metrics could not be loaded. Confirm that training has generated the metrics JSON file.")
        st.exception(exc)

# -----------------------------------------------------------------------------
# Tab 4 — ML Workflow
# -----------------------------------------------------------------------------
with tab_workflow:
    section_heading("04 / MODEL LIFECYCLE", "Machine Learning Workflow", "A transparent view of the steps used to prepare, train, evaluate and deploy the model.")
    workflow = [
        ("01", "Data loading & exploration", "Load 4,464 student records and inspect dimensions, data types, summary statistics and feature distributions.", "#4778e8"),
        ("02", "Missing-value treatment", "Use median imputation for numerical columns and most-frequent imputation for categorical columns.", "#328ed0"),
        ("03", "Encoding & scaling", "Apply One-Hot Encoding to categorical features and StandardScaler to numerical features.", "#16a995"),
        ("04", "Class-imbalance handling", "Apply SMOTE to the training data to address class imbalance during model development.", "#e69a37"),
        ("05", "Model training", "Fit a Logistic Regression classifier within the preprocessing and modelling pipeline.", "#7864d8"),
        ("06", "Model evaluation", "Evaluate held-out performance using confusion matrix, accuracy, precision, recall, F1-score and ROC AUC.", "#d65b82"),
        ("07", "Deployment", "Serialize the trained pipeline with Joblib and load it in the Streamlit prediction application.", "#4778e8"),
    ]
    for number, title, description, accent in workflow:
        st.markdown(
            f"""
            <div style="display:flex;gap:16px;align-items:flex-start;background:#fff;border:1px solid #e7edf5;
                 border-radius:15px;padding:17px 19px;margin:0 0 9px 0;box-shadow:0 3px 12px rgba(23,36,59,.025)">
              <div style="min-width:43px;height:43px;border-radius:13px;background:{accent}18;color:{accent};
                          display:flex;align-items:center;justify-content:center;font-weight:800;font-family:Manrope,sans-serif">{number}</div>
              <div><div style="font-weight:800;color:#17243b;font-size:1rem;margin:1px 0 4px 0">{title}</div>
                   <div style="color:#718096;font-size:.9rem;line-height:1.55">{description}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Deployment details")
    d1, d2, d3 = st.columns(3)
    d1.metric("Web framework", "Streamlit")
    d2.metric("Model persistence", "Joblib")
    d3.metric("Hosting", "Community Cloud")
    st.markdown('<div class="notice">The application uses the existing saved training pipeline. The workflow shown here reflects the project description; verify each step against your training notebook before presenting it as a final technical record.</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown("---")
footer_left, footer_right = st.columns([3, 1])
with footer_left:
    st.caption("STUDENT DEPRESSION ANALYSIS  ·  MACHINE LEARNING PROJECT  ·  PYTHON / SCIKIT-LEARN / STREAMLIT")
with footer_right:
    st.markdown("<div style='text-align:right;color:#718096;font-size:.8rem'>Janaki Kulkarni</div>", unsafe_allow_html=True)

st.markdown('<div class="disclaimer">Disclaimer: This application is an academic demonstration of machine-learning methods. It is not a clinical assessment, diagnosis or substitute for professional mental-health support.</div>', unsafe_allow_html=True)
