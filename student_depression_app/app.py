"""Student Depression Detection - Streamlit app.

Run:  streamlit run app.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

import utils

st.set_page_config(page_title="Student Depression Detector", page_icon="🧠", layout="wide")

HEALTH_ORDER = ["Good", "Normal", "Abnormal", "Critical"]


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
        return "Low", "green"
    if p < 0.66:
        return "Moderate", "orange"
    return "High", "red"


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
df = get_data()

with st.sidebar:
    st.title("🧠 Student Depression Detector")
    st.write(
        "A logistic-regression model (with SMOTE to balance classes) trained on "
        f"**{len(df):,}** student survey responses."
    )
    st.warning(
        "This is a student ML project, **not a medical or diagnostic tool**. "
        "If you or someone you know is struggling, please talk to a doctor, "
        "counsellor or someone you trust."
    )

st.title("Student Depression Detection")
tab_predict, tab_explore, tab_perf = st.tabs(
    ["🔮 Predict", "📊 Data Explorer", "📈 Model Performance"]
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
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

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
        band, color = risk_band(prob)

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction", "Depression likely" if pred == utils.POSITIVE_LABEL else "Depression unlikely")
        m2.metric("Probability of depression", f"{prob:.1%}")
        m3.markdown(f"**Risk level**<br><span style='font-size:1.8rem;color:{color}'>{band}</span>",
                    unsafe_allow_html=True)
        st.progress(min(max(prob, 0.0), 1.0))

        st.markdown("**What pushed this prediction?**")
        contrib = explain_prediction(pipeline, row)
        fig, ax = plt.subplots(figsize=(7, 3))
        colors = ["#e45756" if v > 0 else "#4c78a8" for v in contrib.values[::-1]]
        ax.barh(contrib.index[::-1], contrib.values[::-1], color=colors)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel("Effect on depression risk  (← lowers   |   raises →)")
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
        st.dataframe(df.head(50), use_container_width=True)

    st.subheader("Feature vs. depression")
    feature = st.selectbox("Choose a feature", utils.FEATURE_COLS, key="explore_feature")

    fig, ax = plt.subplots(figsize=(9, 4))
    if feature in utils.CATEGORICAL_COLS:
        order = HEALTH_ORDER if feature == "Health_condition" else None
        sns.countplot(data=df, x=feature, hue=utils.TARGET, order=order, ax=ax)
    else:
        sns.histplot(data=df, x=feature, hue=utils.TARGET, kde=True, ax=ax)
    ax.set_title(f"{utils.LABELS[feature]} vs Depression")
    plt.xticks(rotation=30)
    st.pyplot(fig)
    plt.close(fig)

    if feature in utils.CATEGORICAL_COLS:
        rate = (df.groupby(feature)[utils.TARGET]
                  .apply(lambda s: (s == utils.POSITIVE_LABEL).mean())
                  .sort_values(ascending=False).rename("Depression rate"))
        st.caption("Share of students with depression in each group")
        st.dataframe(rate.map("{:.1%}".format), use_container_width=True)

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
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=metrics["classes"], yticklabels=metrics["classes"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Classification report**")
        rep = pd.DataFrame(report).T.drop(index="accuracy", errors="ignore")
        rep["support"] = rep["support"].astype(int)
        st.dataframe(rep.round(3), use_container_width=True)

    st.markdown("**Most influential features** (logistic-regression coefficients)")
    coefs = pd.Series(metrics["coefficients"])
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(12)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(top.index[::-1], top.values[::-1],
            color=["#e45756" if v > 0 else "#4c78a8" for v in top.values[::-1]])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Coefficient  (positive = raises depression risk)")
    st.pyplot(fig)
    plt.close(fig)
