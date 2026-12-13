"""Student Depression Detection - Streamlit app.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

import utils

st.set_page_config(page_title="Student Depression Detector", page_icon="🧠", layout="wide")

HEALTH_ORDER = ["Good", "Normal", "Abnormal", "Critical"]

TEAL = "#0F6E56"
TEAL_LIGHT = "#5DCAA5"
CORAL = "#D85A30"

sns.set_theme(
    style="whitegrid",
    rc={
        "axes.edgecolor": "#D0D0D0",
        "grid.color": "#ECECEC",
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "figure.facecolor": "white",
    },
)

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
.block-container {padding-top: 1.5rem; max-width: 1150px;}

.hero {background: linear-gradient(90deg, #0F6E56 0%, #5DCAA5 100%);
       padding: 2rem 2.2rem; border-radius: 18px; margin-bottom: 1.4rem;}
.hero h1 {color: #ffffff; margin: 0 0 .35rem 0; font-size: 2.1rem; padding: 0;}
.hero p {color: #ffffff; margin: 0; opacity: .95; font-size: 1.02rem;}
.badges {margin-top: .9rem;}
.badge {display: inline-block; background: rgba(255,255,255,.2); color: #fff;
        padding: .2rem .75rem; border-radius: 20px; font-size: .8rem;
        margin-right: .4rem; font-weight: 500;}

div[data-testid="stMetric"] {background: #F1F7F5; border: 1px solid #D6E8E2;
        padding: 14px 18px; border-radius: 12px;}
div[data-testid="stMetric"] label {color: #5E5E5E;}

button[data-baseweb="tab"] {font-weight: 600; font-size: 1rem;}

div[data-testid="stFormSubmitButton"] > button {
        background: #0F6E56; color: #fff; border: none; border-radius: 10px;
        padding: .65rem 2rem; font-weight: 600; width: 100%;}
div[data-testid="stFormSubmitButton"] > button:hover {background: #085041; color: #fff;}

.result {padding: 1.2rem 1.5rem; border-radius: 14px; font-size: 1.25rem;
         font-weight: 600; margin: .6rem 0 1rem 0;}
.result small {display: block; font-weight: 400; font-size: .9rem; margin-top: .25rem;}
.result.low  {background: #E1F5EE; color: #085041; border: 1px solid #9FE1CB;}
.result.mid  {background: #FAEEDA; color: #633806; border: 1px solid #FAC775;}
.result.high {background: #FAECE7; color: #712B13; border: 1px solid #F5C4B3;}

.footer {text-align: center; color: #878787; font-size: .85rem; margin-top: 2.5rem;}
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Cached loaders
# ----------------------------------------------------------------------------
@st.cache_data
def get_data() -> pd.DataFrame:
    return utils.load_data()


@st.cache_resource(show_spinner=False)
def get_pipeline():
    """Load the saved pipeline; train it once if the .pkl isn't there yet."""
    if not utils.MODEL_PATH.exists():
        with st.spinner("No saved model found - training one now (about a minute)..."):
            from train_model import train
            train()
    return utils.load_pipeline()


@st.cache_data
def get_metrics():
    get_pipeline()  # makes sure metrics.json exists
    return json.loads(utils.METRICS_PATH.read_text())


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def explain_prediction(pipeline, row: pd.DataFrame, top_n: int = 6) -> pd.Series:
    """Per-feature contribution (coefficient x scaled value) to the log-odds."""
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    X = pre.transform(row)
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
    coefs = clf.coef_[0]
    if list(pipeline.classes_).index(utils.POSITIVE_LABEL) == 0:
        coefs = -coefs
    contrib = pd.Series(X[0] * coefs, index=names)
    contrib = contrib[contrib != 0]
    return contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(top_n)


def risk_band(p: float):
    if p < 0.33:
        return "Low", "low"
    if p < 0.66:
        return "Moderate", "mid"
    return "High", "high"


def clean_axes(ax):
    sns.despine(ax=ax)
    return ax


# ----------------------------------------------------------------------------
# Sidebar and header
# ----------------------------------------------------------------------------
df = get_data()
PALETTE = {v: (CORAL if v == utils.POSITIVE_LABEL else TEAL) for v in df[utils.TARGET].unique()}

with st.sidebar:
    st.header("About")
    st.write(
        "A logistic-regression model (with SMOTE to balance classes) trained on "
        f"**{len(df):,}** student survey responses."
    )
    st.warning(
        "This is a student ML project, **not a medical or diagnostic tool**. "
        "If you or someone you know is struggling, please talk to a doctor, "
        "counsellor or someone you trust."
    )
    st.markdown("**Built by Janaki Kulkarni**")
    st.markdown("[GitHub repository](https://github.com/janaki-tech/student-depression-analysis)")
    st.caption("Python · scikit-learn · SMOTE · Streamlit")

st.markdown(
    """
<div class="hero">
  <h1>🧠 Student Depression Detector</h1>
  <p>Enter a student's details to see the model's predicted likelihood of depression,
     explore the dataset, and review how well the model performs.</p>
  <div class="badges">
    <span class="badge">Logistic Regression</span>
    <span class="badge">SMOTE</span>
    <span class="badge">scikit-learn pipeline</span>
    <span class="badge">Streamlit</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

tab_predict, tab_explore, tab_perf, tab_about = st.tabs(
    ["🔮 Predict", "📊 Data Explorer", "📈 Model Performance", "🧩 How it works"]
)

# ----------------------------------------------------------------------------
# Tab 1 - Predict
# ----------------------------------------------------------------------------
with tab_predict:
    st.subheader("Enter student details")

    cats = {c: sorted(df[c].unique().tolist()) for c in utils.CATEGORICAL_COLS}
    cats["Health_condition"] = [h for h in HEALTH_ORDER if h in cats["Health_condition"]]
    L = utils.LABELS

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox(L["Gender"], cats["Gender"])
            age = st.slider(L["Age"], int(df["Age"].min()), int(df["Age"].max()), int(df["Age"].median()))
            family = st.selectbox(L["Family_background"], cats["Family_background"])
            home = st.selectbox(L["Home_division"], cats["Home_division"])
        with c2:
            relationship = st.selectbox(L["Relationship_status"], cats["Relationship_status"])
            marital = st.selectbox(L["Marital_status"], cats["Marital_status"])
            living = st.selectbox(L["Living_style"], cats["Living_style"])
            friends = st.selectbox(L["friend_circle"], cats["friend_circle"])
        with c3:
            semester = st.slider(
                L["Current_semester"], int(df["Current_semester"].min()),
                int(df["Current_semester"].max()), int(df["Current_semester"].median()),
            )
            cgpa = st.slider(L["CGPA"], float(df["CGPA"].min()), float(df["CGPA"].max()),
                             float(round(df["CGPA"].median(), 2)), step=0.01)
            health = st.selectbox(L["Health_condition"], cats["Health_condition"])
            cost = st.number_input(
                L["Cost_without_study"], min_value=0, max_value=int(df["Cost_without_study"].max() * 2),
                value=int(df["Cost_without_study"].median()), step=500,
            )
        submitted = st.form_submit_button("Predict")

    if submitted:
        pipeline = get_pipeline()
        row = pd.DataFrame([{
            "Gender": gender, "Age": age, "Family_background": family,
            "Relationship_status": relationship, "Marital_status": marital,
            "Living_style": living, "Current_semester": semester, "CGPA": cgpa,
            "friend_circle": friends, "Health_condition": health,
            "Cost_without_study": cost, "Home_division": home,
        }])[utils.FEATURE_COLS]

        pos_idx = list(pipeline.classes_).index(utils.POSITIVE_LABEL)
        prob = float(pipeline.predict_proba(row)[0, pos_idx])
        pred = pipeline.predict(row)[0]
        band, css = risk_band(prob)
        likely = pred == utils.POSITIVE_LABEL

        st.divider()
        st.markdown(
            f'<div class="result {css}">'
            f'{"Higher likelihood of depression" if likely else "Lower likelihood of depression"}'
            f"<small>{band} risk level · {prob:.1%} model probability</small></div>",
            unsafe_allow_html=True,
        )
        m1, m2 = st.columns(2)
        m1.metric("Probability of depression", f"{prob:.1%}")
        m2.metric("Risk level", band)
        st.progress(min(max(prob, 0.0), 1.0))
        st.caption("Educational tool only. This is a statistical prediction, not a medical diagnosis.")

        st.markdown("**What pushed this prediction?**")
        contrib = explain_prediction(pipeline, row)
        fig, ax = plt.subplots(figsize=(7, 3))
        colors = [CORAL if v > 0 else TEAL for v in contrib.values[::-1]]
        ax.barh(contrib.index[::-1], contrib.values[::-1], color=colors)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel("Effect on depression risk  (← lowers   |   raises →)")
        clean_axes(ax)
        st.pyplot(fig)
        plt.close(fig)

# ----------------------------------------------------------------------------
# Tab 2 - Data explorer
# ----------------------------------------------------------------------------
with tab_explore:
    st.subheader("Dataset overview")
    k1, k2, k3 = st.columns(3)
    k1.metric("Rows", f"{len(df):,}")
    k2.metric("Features", len(utils.FEATURE_COLS))
    k3.metric("Depression rate", f"{(df[utils.TARGET] == utils.POSITIVE_LABEL).mean():.1%}")

    with st.expander("Preview data", expanded=False):
        st.dataframe(df.head(50))

    st.subheader("Feature vs. depression")
    feature = st.selectbox("Choose a feature", utils.FEATURE_COLS, key="explore_feature")

    fig, ax = plt.subplots(figsize=(9, 4))
    if feature in utils.CATEGORICAL_COLS:
        order = HEALTH_ORDER if feature == "Health_condition" else None
        sns.countplot(data=df, x=feature, hue=utils.TARGET, order=order, palette=PALETTE, ax=ax)
    else:
        sns.histplot(data=df, x=feature, hue=utils.TARGET, kde=True, palette=PALETTE, ax=ax)
    ax.set_title(f"{utils.LABELS[feature]} vs Depression")
    plt.xticks(rotation=30)
    clean_axes(ax)
    st.pyplot(fig)
    plt.close(fig)

    if feature in utils.CATEGORICAL_COLS:
        rate = (df.groupby(feature)[utils.TARGET]
                  .apply(lambda s: (s == utils.POSITIVE_LABEL).mean())
                  .sort_values(ascending=False).rename("Depression rate"))
        st.caption("Share of students with depression in each group")
        st.dataframe(rate.map("{:.1%}".format))

# ----------------------------------------------------------------------------
# Tab 3 - Model performance
# ----------------------------------------------------------------------------
with tab_perf:
    metrics = get_metrics()
    report = metrics["report"]
    pos = utils.POSITIVE_LABEL

    st.subheader("Held-out test set performance")
    st.caption(f"Trained on {metrics['n_train']:,} rows, tested on {metrics['n_test']:,} rows.")

    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{report['accuracy']:.1%}")
    b.metric(f"Precision ({pos})", f"{report[pos]['precision']:.1%}")
    c.metric(f"Recall ({pos})", f"{report[pos]['recall']:.1%}")
    d.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion matrix**")
        cm = np.array(metrics["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False,
                    xticklabels=metrics["classes"], yticklabels=metrics["classes"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Classification report**")
        rep = pd.DataFrame(report).T.drop(index="accuracy", errors="ignore")
        rep["support"] = rep["support"].astype(int)
        st.dataframe(rep.round(3))

    st.markdown("**Most influential features** (logistic-regression coefficients)")
    coefs = pd.Series(metrics["coefficients"])
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(12)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(top.index[::-1], top.values[::-1],
            color=[CORAL if v > 0 else TEAL for v in top.values[::-1]])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Coefficient  (positive = raises depression risk)")
    clean_axes(ax)
    st.pyplot(fig)
    plt.close(fig)

# ----------------------------------------------------------------------------
# Tab 4 - How it works
# ----------------------------------------------------------------------------
with tab_about:
    st.subheader("How the model was built")
    img = Path(__file__).parent / "pipeline_3d.png"
    left, right = st.columns([1, 1])
    with left:
        st.markdown(
            f"""
- **Data:** {len(df):,} student records, {len(utils.FEATURE_COLS)} input features, one target (depression status)
- **Missing values:** median imputation (numeric), most-frequent imputation (categorical)
- **Encoding and scaling:** One-Hot Encoding and StandardScaler
- **Class imbalance:** SMOTE applied to the training data only
- **Model:** Logistic Regression inside a single scikit-learn pipeline
- **Evaluation:** confusion matrix, precision, recall, F1-score, ROC AUC
- **Deployment:** pipeline saved with Joblib and served with Streamlit
"""
        )
        st.info(
            "This project is for academic and educational purposes and is not a "
            "substitute for professional mental-health support."
        )
    with right:
        if img.exists():
            st.image(str(img), caption="Project pipeline")

st.markdown(
    '<div class="footer">Built with Streamlit · Educational project · Janaki Kulkarni</div>',
    unsafe_allow_html=True,
)
