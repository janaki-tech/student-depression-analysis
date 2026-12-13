
"""
Student Depression Analysis | ML Studio
Run: streamlit run app.py
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import utils

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Student Insights | ML Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

sns.set_theme(style="whitegrid")

# ============================================================
# 2. PROFESSIONAL RESPONSIVE DESIGN
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #f4f7fc;
    --white: #ffffff;
    --navy: #14213d;
    --blue: #4778ee;
    --purple: #8065d9;
    --teal: #16a995;
    --muted: #718096;
    --border: #e5eaf2;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--bg);
    color: var(--navy);
}

.block-container {
    max-width: 1500px;
    padding: 2rem 2rem 3rem 2rem;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--navy);
    letter-spacing: -0.5px;
}

[data-testid="stSidebar"] {
    background: #111e36;
}

[data-testid="stSidebar"] * {
    color: #eaf0ff !important;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 18px;
    box-shadow: 0 4px 15px rgba(20,33,61,0.04);
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: var(--navy) !important;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px;
}

.hero {
    padding: 34px;
    border-radius: 22px;
    color: white;
    background:
        radial-gradient(circle at 85% 15%, #567bdc 0%, transparent 30%),
        linear-gradient(120deg, #101e39, #23477f 65%, #426fe0);
    margin-bottom: 25px;
    box-shadow: 0 12px 35px rgba(28,55,100,.13);
}

.hero-label {
    color: #a9c5ff;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 700;
}

.hero h1 {
    color: white !important;
    font-size: clamp(27px, 4vw, 43px);
    margin: 12px 0;
}

.hero p {
    color: #dbe6ff;
    font-size: 15px;
    max-width: 750px;
}

.chip {
    display: inline-block;
    padding: 7px 13px;
    margin: 12px 7px 0 0;
    border-radius: 30px;
    border: 1px solid #ffffff50;
    color: white;
    font-size: 12px;
    background: #ffffff15;
}

.eyebrow {
    color: var(--blue);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 5px;
}

.subtitle {
    color: var(--muted);
    font-size: 14px;
    margin-top: -8px;
    margin-bottom: 20px;
}

.notice {
    background: #edf4ff;
    border: 1px solid #d9e6ff;
    color: #36527d;
    padding: 14px;
    border-radius: 12px;
    font-size: 13px;
    margin: 12px 0;
}

.disclaimer {
    background: #fff7e7;
    border: 1px solid #f1dfb9;
    color: #785b26;
    padding: 14px;
    border-radius: 12px;
    font-size: 12px;
    margin-top: 20px;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: linear-gradient(110deg, #4778ee, #8065d9);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    color: white;
    border: none;
    background: #315fd0;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    border-bottom: 1px solid var(--border);
}

.stTabs [data-baseweb="tab"] {
    padding: 12px 15px;
    font-weight: 700;
}

.stTabs [aria-selected="true"] {
    color: var(--blue) !important;
    border-bottom: 3px solid var(--blue) !important;
}

.workflow-card {
    background: white;
    border: 1px solid #e5eaf2;
    border-radius: 15px;
    padding: 19px;
    margin-bottom: 10px;
    display: flex;
    gap: 16px;
    align-items: center;
    box-shadow: 0 3px 12px rgba(20,33,61,.035);
}

.workflow-number {
    min-width: 43px;
    height: 43px;
    display: flex;
    justify-content: center;
    align-items: center;
    border-radius: 13px;
    background: #edf2ff;
    color: #4778ee;
    font-weight: 800;
}

.workflow-title {
    font-weight: 800;
    color: #17243b;
}

.workflow-desc {
    font-size: 13px;
    color: #718096;
    margin-top: 4px;
}

@media(max-width: 768px) {
    .block-container {
        padding: 1rem .8rem 2rem .8rem;
    }

    .hero {
        padding: 23px 18px;
    }

    .hero h1 {
        font-size: 27px;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 9px 7px;
        font-size: 11px;
    }

    .workflow-card {
        padding: 13px;
        gap: 10px;
    }
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD DATA AND MODEL
# ============================================================

@st.cache_data(show_spinner=False)
def load_data():
    return utils.load_data()


@st.cache_resource(show_spinner=False)
def load_model():
    if not utils.MODEL_PATH.exists():
        from train_model import train
        train()

    return utils.load_pipeline()


@st.cache_data(show_spinner=False)
def load_metrics():
    load_model()
    return json.loads(utils.METRICS_PATH.read_text(encoding="utf-8"))


try:
    df = load_data()
except Exception as e:
    st.error("Unable to load dataset. Check utils.py and dataset path.")
    st.exception(e)
    st.stop()


required = utils.FEATURE_COLS + [utils.TARGET]

missing = [c for c in required if c not in df.columns]

if missing:
    st.error(f"Missing dataset columns: {missing}")
    st.stop()


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def heading(label, title, description):
    st.markdown(
        f"<div class='eyebrow'>{label}</div>"
        f"<h2>{title}</h2>"
        f"<div class='subtitle'>{description}</div>",
        unsafe_allow_html=True
    )


def chart_style(ax):
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#edf1f7")
    ax.set_axisbelow(True)

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    ax.tick_params(colors="#64748b")


def explain_prediction(model, row):
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    transformed = preprocessor.transform(row)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    names = [
        n.split("__", 1)[-1]
        for n in preprocessor.get_feature_names_out()
    ]

    coefficients = classifier.coef_[0]

    if list(model.classes_).index(utils.POSITIVE_LABEL) == 0:
        coefficients = -coefficients

    values = pd.Series(
        transformed[0] * coefficients,
        index=names
    )

    values = values[values != 0]

    return values.reindex(
        values.abs().sort_values(ascending=False).index
    ).head(8)


# ============================================================
# 5. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:white'>🧠 ML STUDIO</h2>",
        unsafe_allow_html=True
    )

    st.caption("STUDENT INSIGHTS / MACHINE LEARNING")

    st.divider()

    st.markdown("### PROJECT OVERVIEW")

    st.metric("Dataset Records", f"{len(df):,}")

    st.metric("Input Features", len(utils.FEATURE_COLS))

    st.divider()

    st.markdown("### MODEL CONFIGURATION")

    st.markdown("""
    **Algorithm:** Logistic Regression

    **Class Balancing:** SMOTE

    **Preprocessing:** Scikit-learn

    **Deployment:** Streamlit

    **Model Storage:** Joblib
    """)

    st.divider()

    st.caption("Developed by Janaki Kulkarni")


# ============================================================
# 6. HERO SECTION
# ============================================================

st.markdown("""
<div class="hero">

    <div class="hero-label">
        APPLIED MACHINE LEARNING / STUDENT INSIGHTS
    </div>

    <h1>Student Depression Analysis</h1>

    <p>
    An interactive machine learning application designed to
    explore student survey data, understand patterns and
    generate predictions using a trained Logistic Regression model.
    </p>

    <span class="chip">● Logistic Regression</span>
    <span class="chip">◈ SMOTE</span>
    <span class="chip">↗ Streamlit Cloud</span>

</div>
""", unsafe_allow_html=True)


# ============================================================
# 7. PROJECT METRICS
# ============================================================

positive_rate = (
    df[utils.TARGET] == utils.POSITIVE_LABEL
).mean()

m1, m2, m3, m4 = st.columns(4)

m1.metric("Total Records", f"{len(df):,}")
m2.metric("Input Features", len(utils.FEATURE_COLS))
m3.metric("Target Classes", df[utils.TARGET].nunique())
m4.metric("Positive Class Share", f"{positive_rate:.1%}")


# ============================================================
# 8. NAVIGATION
# ============================================================

tab_predict, tab_data, tab_model, tab_workflow = st.tabs([
    "◉ Prediction Studio",
    "▦ Data Intelligence",
    "⌁ Model Performance",
    "⇢ ML Workflow"
])


# ============================================================
# 9. PREDICTION STUDIO
# ============================================================

with tab_predict:

    heading(
        "01 / INFERENCE",
        "Prediction Studio",
        "Enter student information to generate a prediction using the trained model."
    )

    st.markdown("""
    <div class="notice">
    This model produces statistical predictions based on the
    dataset. It is an academic demonstration, not a clinical tool.
    </div>
    """, unsafe_allow_html=True)

    categories = {
        col: sorted(df[col].dropna().unique().tolist())
        for col in utils.CATEGORICAL_COLS
    }

    if "Health_condition" in categories:

        health_order = ["Good", "Normal", "Abnormal", "Critical"]

        categories["Health_condition"] = (
            [x for x in health_order if x in categories["Health_condition"]]
            + [
                x for x in categories["Health_condition"]
                if x not in health_order
            ]
        )

    labels = utils.LABELS

    with st.container(border=True):

        st.markdown("### Student Information")

        with st.form("prediction_form"):

            c1, c2, c3 = st.columns(3)

            with c1:

                gender = st.selectbox(
                    labels["Gender"],
                    categories["Gender"]
                )

                age = st.slider(
                    labels["Age"],
                    int(df["Age"].min()),
                    int(df["Age"].max()),
                    int(df["Age"].median())
                )

                family = st.selectbox(
                    labels["Family_background"],
                    categories["Family_background"]
                )

                home = st.selectbox(
                    labels["Home_division"],
                    categories["Home_division"]
                )

            with c2:

                relationship = st.selectbox(
                    labels["Relationship_status"],
                    categories["Relationship_status"]
                )

                marital = st.selectbox(
                    labels["Marital_status"],
                    categories["Marital_status"]
                )

                living = st.selectbox(
                    labels["Living_style"],
                    categories["Living_style"]
                )

                friends = st.selectbox(
                    labels["friend_circle"],
                    categories["friend_circle"]
                )

            with c3:

                semester = st.slider(
                    labels["Current_semester"],
                    int(df["Current_semester"].min()),
                    int(df["Current_semester"].max()),
                    int(df["Current_semester"].median())
                )

                cgpa = st.slider(
                    labels["CGPA"],
                    float(df["CGPA"].min()),
                    float(df["CGPA"].max()),
                    float(round(df["CGPA"].median(), 2)),
                    step=0.01
                )

                health = st.selectbox(
                    labels["Health_condition"],
                    categories["Health_condition"]
                )

                cost = st.number_input(
                    labels["Cost_without_study"],
                    min_value=0,
                    max_value=max(1, int(df["Cost_without_study"].max() * 2)),
                    value=int(df["Cost_without_study"].median()),
                    step=500
                )

            submitted = st.form_submit_button(
                "Generate Prediction →",
                use_container_width=True
            )

    if submitted:

        try:

            model = load_model()

            input_data = pd.DataFrame([{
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
                "Home_division": home
            }])[utils.FEATURE_COLS]

            positive_index = list(model.classes_).index(
                utils.POSITIVE_LABEL
            )

            probability = float(
                model.predict_proba(input_data)[0, positive_index]
            )

            prediction = model.predict(input_data)[0]

            st.markdown("### Model Output")

            with st.container(border=True):

                a, b = st.columns(2)

                with a:

                    st.markdown("#### Predicted Class")

                    st.markdown(
                        f"## {prediction}"
                    )

                    st.caption(
                        "Predicted dataset class"
                    )

                with b:

                    st.metric(
                        "Positive Class Probability",
                        f"{probability:.1%}"
                    )

            st.progress(
                min(max(probability, 0), 1),
                text="Estimated model probability for the positive class"
            )

            st.markdown("### Feature Contribution Analysis")

            contributions = explain_prediction(
                model,
                input_data
            )

            if not contributions.empty:

                fig, ax = plt.subplots(
                    figsize=(9, 4)
                )

                values = contributions.values[::-1]
                names = contributions.index[::-1]

                colors = [
                    "#e16a76" if v > 0 else "#4778ee"
                    for v in values
                ]

                ax.barh(
                    names,
                    values,
                    color=colors
                )

                ax.axvline(0, color="gray")

                ax.set_xlabel(
                    "Contribution to model log-odds"
                )

                chart_style(ax)

                fig.tight_layout()

                st.pyplot(fig, use_container_width=True)

                plt.close(fig)

        except Exception as e:

            st.error("Prediction failed. Check your model and feature configuration.")

            st.exception(e)


# ============================================================
# 10. DATA INTELLIGENCE
# ============================================================

with tab_data:

    heading(
        "02 / EXPLORATION",
        "Data Intelligence",
        "Explore dataset structure, feature distributions and relationships."
    )

    a, b, c = st.columns(3)

    a.metric("Records", f"{len(df):,}")

    b.metric("Features", len(utils.FEATURE_COLS))

    c.metric(
        "Missing Values",
        int(df[required].isna().sum().sum())
    )

    with st.expander("Explore Dataset Preview"):

        st.dataframe(
            df.head(50),
            use_container_width=True
        )

    with st.expander("Statistical Summary"):

        st.dataframe(
            df[utils.FEATURE_COLS].describe(include="all").T,
            use_container_width=True
        )

    st.markdown("### Feature Analysis")

    feature = st.selectbox(
        "Choose a feature",
        utils.FEATURE_COLS
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    if feature in utils.CATEGORICAL_COLS:

        sns.countplot(
            data=df,
            x=feature,
            hue=utils.TARGET,
            ax=ax
        )

        plt.xticks(rotation=30, ha="right")

    else:

        sns.histplot(
            data=df,
            x=feature,
            hue=utils.TARGET,
            kde=True,
            ax=ax
        )

    ax.set_title(
        f"{utils.LABELS[feature]} vs Target",
        loc="left"
    )

    chart_style(ax)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)

    if feature in utils.CATEGORICAL_COLS:

        st.markdown("### Target Share by Category")

        rate = (
            df.groupby(feature, dropna=False)[utils.TARGET]
            .apply(
                lambda x: (x == utils.POSITIVE_LABEL).mean()
            )
            .sort_values(ascending=False)
            .map("{:.1%}".format)
        )

        st.dataframe(
            rate.rename("Positive Class Share"),
            use_container_width=True
        )


# ============================================================
# 11. MODEL PERFORMANCE
# ============================================================

with tab_model:

    heading(
        "03 / VALIDATION",
        "Model Performance",
        "Evaluation results from the saved model training metrics."
    )

    try:

        metrics = load_metrics()

        report = metrics["report"]

        positive = utils.POSITIVE_LABEL

        st.caption(
            f"Training samples: {metrics['n_train']:,} | "
            f"Testing samples: {metrics['n_test']:,}"
        )

        a, b, c, d = st.columns(4)

        a.metric(
            "Accuracy",
            f"{report['accuracy']:.1%}"
        )

        b.metric(
            "Precision",
            f"{report[positive]['precision']:.1%}"
        )

        c.metric(
            "Recall",
            f"{report[positive]['recall']:.1%}"
        )

        d.metric(
            "ROC AUC",
            f"{metrics['roc_auc']:.3f}"
        )

        left, right = st.columns(2)

        with left:

            st.markdown("### Confusion Matrix")

            cm = np.array(
                metrics["confusion_matrix"]
            )

            fig, ax = plt.subplots(figsize=(5, 4))

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=metrics["classes"],
                yticklabels=metrics["classes"],
                ax=ax
            )

            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")

            fig.tight_layout()

            st.pyplot(fig, use_container_width=True)

            plt.close(fig)

        with right:

            st.markdown("### Classification Report")

            classification = pd.DataFrame(report).T

            classification = classification.drop(
                index="accuracy",
                errors="ignore"
            )

            st.dataframe(
                classification.round(3),
                use_container_width=True
            )

        st.markdown("### Model Feature Importance")

        coefficients = pd.Series(
            metrics["coefficients"],
            dtype=float
        )

        top = coefficients.reindex(
            coefficients.abs().sort_values(
                ascending=False
            ).index
        ).head(12)

        fig, ax = plt.subplots(figsize=(10, 5))

        vals = top.values[::-1]

        ax.barh(
            top.index[::-1],
            vals,
            color=[
                "#e16a76" if x > 0 else "#4778ee"
                for x in vals
            ]
        )

        ax.axvline(0, color="gray")

        ax.set_xlabel("Logistic Regression Coefficient")

        chart_style(ax)

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

        st.caption(
            "Coefficient values describe the fitted model's associations "
            "with its output; they do not establish causation."
        )

    except Exception as e:

        st.error(
            "Unable to load model metrics. Check your metrics JSON file."
        )

        st.exception(e)


# ============================================================
# 12. MACHINE LEARNING WORKFLOW
# ============================================================

with tab_workflow:

    heading(
        "04 / MODEL LIFECYCLE",
        "Machine Learning Workflow",
        "The complete journey from raw student data to an interactive application."
    )

    workflow = [

        (
            "01",
            "Data Collection & Exploration",
            "Load 4,464 records and inspect data types, dimensions, statistics and distributions.",
            "#4778ee"
        ),

        (
            "02",
            "Data Preprocessing",
            "Identify numerical and categorical features and prepare the dataset.",
            "#328ed0"
        ),

        (
            "03",
            "Missing Value Handling",
            "Median imputation for numerical features and most-frequent imputation for categorical features.",
            "#16a995"
        ),

        (
            "04",
            "Encoding & Scaling",
            "Apply One-Hot Encoding and StandardScaler to prepare model inputs.",
            "#e69a37"
        ),

        (
            "05",
            "Class Balancing",
            "Use SMOTE on training data to address class imbalance.",
            "#8065d9"
        ),

        (
            "06",
            "Model Development",
            "Train a Logistic Regression classifier using the machine learning pipeline.",
            "#d65b82"
        ),

        (
            "07",
            "Model Evaluation",
            "Evaluate using accuracy, precision, recall, F1-score and confusion matrix.",
            "#4778ee"
        ),

        (
            "08",
            "Model Deployment",
            "Save the trained pipeline using Joblib and deploy the interface using Streamlit.",
            "#16a995"
        )

    ]

    for number, title, description, color in workflow:

        st.markdown(
            f"""
            <div class="workflow-card">

                <div class="workflow-number"
                     style="background:{color}18;color:{color}">
                    {number}
                </div>

                <div>
                    <div class="workflow-title">
                        {title}
                    </div>

                    <div class="workflow-desc">
                        {description}
                    </div>
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )

        if number != "08":

            st.markdown(
                "<div style='text-align:center;color:#9aabc3;"
                "font-size:20px;margin:-5px 0 5px 0'>↓</div>",
                unsafe_allow_html=True
            )

    st.markdown("### Deployment Architecture")

    x, y, z = st.columns(3)

    x.metric("Framework", "Streamlit")

    y.metric("Model Storage", "Joblib")

    z.metric("Hosting", "Community Cloud")

    st.markdown(
        '<div class="notice">The workflow describes the project methodology. '
        'Confirm each step against your training notebook before presenting it '
        'as an implementation detail.</div>',
        unsafe_allow_html=True
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.markdown("""
<div style="text-align:center;padding:15px;color:#718096">

    <b>STUDENT DEPRESSION ANALYSIS</b>

    <br><br>

    Machine Learning · Predictive Analytics · Python · Streamlit

    <br><br>

    Developed by Janaki Kulkarni

</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer">
Disclaimer: This project is developed for academic and educational purposes.
The model output is a statistical prediction based on the dataset and is not
a clinical assessment or mental-health diagnosis. It should not be used to
label or make decisions about individual students.
</div>
""", unsafe_allow_html=True)
