"""Student Depression Risk - analytics dashboard (Streamlit + Plotly).

Run:  streamlit run app.py
Needs: streamlit pandas numpy plotly scikit-learn imbalanced-learn joblib
"""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import utils

st.set_page_config(
    page_title="Student Depression Risk | Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Design tokens
# ----------------------------------------------------------------------------
INK = "#1B2430"
MUTED = "#6B7585"
PAPER = "#F6F7F9"
LINE = "#E3E6EB"
BLUE = "#2F5BEA"      # primary / neutral series
RISK = "#D64550"      # depression / risk-raising
SAFE = "#2E9E6B"      # no depression / risk-lowering
AMBER = "#E8A33D"
HEALTH_ORDER = ["Good", "Normal", "Abnormal", "Critical"]
POS = utils.POSITIVE_LABEL

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] {{font-family: 'Inter', sans-serif; color: {INK};}}
.block-container {{padding-top: 1.4rem; max-width: 1280px;}}
#MainMenu, footer {{visibility: hidden;}}

.topbar {{display:flex; align-items:baseline; justify-content:space-between;
          border-bottom: 1px solid {LINE}; padding-bottom: .8rem; margin-bottom: 1rem;}}
.topbar h1 {{font-size: 1.55rem; font-weight: 700; margin: 0; padding: 0; letter-spacing: -.01em;}}
.topbar span {{color: {MUTED}; font-size: .9rem;}}

div[data-testid="stMetric"] {{background: #fff; border: 1px solid {LINE};
        border-left: 4px solid {BLUE}; padding: 12px 16px; border-radius: 8px;}}
div[data-testid="stMetric"] label p {{color: {MUTED}; font-size: .8rem; font-weight: 500;}}
div[data-testid="stMetricValue"] {{font-weight: 700; font-size: 1.6rem;}}

button[data-baseweb="tab"] {{font-weight: 600;}}
div[data-testid="stFormSubmitButton"] > button {{background: {BLUE}; color: #fff;
        border: none; border-radius: 8px; font-weight: 600; width: 100%; padding: .6rem;}}
div[data-testid="stFormSubmitButton"] > button:hover {{background: #1F44C4; color:#fff;}}

.callout {{border: 1px solid {LINE}; background: #fff; border-radius: 8px;
           padding: .9rem 1.1rem; margin: .4rem 0 1rem 0;}}
.callout b {{display:block; margin-bottom:.2rem;}}
.verdict {{border-radius: 8px; padding: .9rem 1.1rem; font-weight: 600; margin-bottom: .6rem;}}
.verdict small {{display:block; font-weight: 400; margin-top: .2rem; opacity: .85;}}
.verdict.low  {{background:#E6F4EC; color:#14532D; border:1px solid #B7DFC8;}}
.verdict.mid  {{background:#FCF1DC; color:#6B4A0B; border:1px solid #F1D49A;}}
.verdict.high {{background:#FBE7E9; color:#7A1F27; border:1px solid #F0B9BF;}}
</style>
""",
    unsafe_allow_html=True,
)


def style(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply one consistent look to every Plotly chart."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family="Inter, sans-serif", color=INK, size=12),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
        title=dict(font=dict(size=14), x=0.0),
    )
    fig.update_xaxes(gridcolor="#EEF0F3", linecolor=LINE, zeroline=False)
    fig.update_yaxes(gridcolor="#EEF0F3", linecolor=LINE, zeroline=False)
    return fig


def show(fig: go.Figure, key: str):
    st.plotly_chart(fig, use_container_width=True, key=key, config={"displaylogo": False})


# ----------------------------------------------------------------------------
# Data / model loaders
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
def get_metrics() -> dict:
    get_pipeline()  # makes sure metrics.json exists
    return json.loads(utils.METRICS_PATH.read_text())


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def label(col: str) -> str:
    return utils.LABELS.get(col, col.replace("_", " "))


def wilson_ci(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def rate_table(frame: pd.DataFrame, by) -> pd.DataFrame:
    """Depression rate, sample size and 95% CI per group."""
    rows = []
    for key, g in frame.groupby(by, observed=True):
        k = int((g[utils.TARGET] == POS).sum())
        p, lo, hi = wilson_ci(k, len(g))
        rows.append({"group": str(key), "n": len(g), "cases": k, "rate": p, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def risk_band(p: float):
    if p < 0.33:
        return "Low", "low"
    if p < 0.66:
        return "Moderate", "mid"
    return "High", "high"


def explain_prediction(pipeline, row: pd.DataFrame, top_n: int = 8) -> pd.Series:
    """Per-feature contribution (coefficient x scaled value) to the log-odds."""
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    X = pre.transform(row)
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    names = [n.split("__", 1)[-1].replace("_", " ") for n in pre.get_feature_names_out()]
    coefs = clf.coef_[0]
    if list(pipeline.classes_).index(POS) == 0:
        coefs = -coefs
    contrib = pd.Series(X[0] * coefs, index=names)
    contrib = contrib[contrib != 0]
    return contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(top_n)


def gauge(prob: float, base_rate: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 46, "color": INK}},
            delta={
                "reference": base_rate * 100,
                "suffix": " pts vs dataset",
                "increasing": {"color": RISK},
                "decreasing": {"color": SAFE},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": LINE},
                "bar": {"color": INK, "thickness": 0.22},
                "bgcolor": "white",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 33], "color": "#CFEBDC"},
                    {"range": [33, 66], "color": "#F8E2B4"},
                    {"range": [66, 100], "color": "#F1B9BE"},
                ],
                "threshold": {"line": {"color": BLUE, "width": 3}, "thickness": 0.85, "value": base_rate * 100},
            },
        )
    )
    fig.update_layout(
        height=300, margin=dict(l=20, r=20, t=30, b=0), paper_bgcolor="white",
        font=dict(family="Inter, sans-serif"),
    )
    return fig


# ----------------------------------------------------------------------------
# Load + global filters
# ----------------------------------------------------------------------------
df = get_data()
cat_cols = list(utils.CATEGORICAL_COLS)
num_cols = [c for c in utils.FEATURE_COLS if c not in cat_cols]
COLOR_MAP = {v: (RISK if v == POS else SAFE) for v in df[utils.TARGET].unique()}

with st.sidebar:
    st.markdown("### Cohort filters")
    st.caption("Apply to the Overview and Explorer tabs.")
    sel_gender = st.multiselect(label("Gender"), sorted(df["Gender"].unique()), default=sorted(df["Gender"].unique()))
    age_lo, age_hi = int(df["Age"].min()), int(df["Age"].max())
    sel_age = st.slider(label("Age"), age_lo, age_hi, (age_lo, age_hi))
    sem_lo, sem_hi = int(df["Current_semester"].min()), int(df["Current_semester"].max())
    sel_sem = st.slider(label("Current_semester"), sem_lo, sem_hi, (sem_lo, sem_hi))
    health_opts = [h for h in HEALTH_ORDER if h in df["Health_condition"].unique()]
    sel_health = st.multiselect(label("Health_condition"), health_opts, default=health_opts)

    st.divider()
    st.warning(
        "Student ML project, **not a medical or diagnostic tool**. If you or someone you "
        "know is struggling, please talk to a doctor, counsellor or someone you trust."
    )
    st.markdown("**Janaki Kulkarni**  \n[GitHub repository](https://github.com/janaki-tech/student-depression-analysis)")

mask = (
    df["Gender"].isin(sel_gender)
    & df["Age"].between(*sel_age)
    & df["Current_semester"].between(*sel_sem)
    & df["Health_condition"].isin(sel_health)
)
fdf = df[mask]
base_rate_all = (df[utils.TARGET] == POS).mean()

st.markdown(
    f'<div class="topbar"><h1>Student Depression Risk</h1>'
    f'<span>{len(fdf):,} of {len(df):,} students in view</span></div>',
    unsafe_allow_html=True,
)

tab_over, tab_risk, tab_explore, tab_perf, tab_method = st.tabs(
    ["Overview", "Risk assessment", "Explorer", "Model performance", "Methodology"]
)

# ----------------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------------
with tab_over:
    if fdf.empty:
        st.info("No students match the current filters. Widen them in the sidebar.")
    else:
        metrics = get_metrics()
        rep = metrics["report"]
        cohort_rate = (fdf[utils.TARGET] == POS).mean()

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Students in view", f"{len(fdf):,}")
        k2.metric("Depression rate", f"{cohort_rate:.1%}",
                  delta=f"{(cohort_rate - base_rate_all) * 100:+.1f} pts vs all", delta_color="inverse")
        k3.metric("Average CGPA", f"{fdf['CGPA'].mean():.2f}")
        k4.metric("Model recall", f"{rep[POS]['recall']:.1%}")
        k5.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")

        st.write("")
        c1, c2 = st.columns([3, 2])
        with c1:
            driver = st.selectbox(
                "Break down depression rate by", cat_cols,
                format_func=label, key="overview_driver",
            )
            t = rate_table(fdf, driver)
            if driver == "Health_condition":
                t["group"] = pd.Categorical(t["group"], HEALTH_ORDER, ordered=True)
                t = t.sort_values("group")
            else:
                t = t.sort_values("rate", ascending=False)
            fig = go.Figure(
                go.Bar(
                    x=t["group"].astype(str), y=t["rate"] * 100,
                    marker_color=BLUE,
                    error_y=dict(type="data", symmetric=False,
                                 array=(t["hi"] - t["rate"]) * 100,
                                 arrayminus=(t["rate"] - t["lo"]) * 100,
                                 color=MUTED, thickness=1.2),
                    customdata=np.c_[t["n"], t["cases"]],
                    hovertemplate="%{x}<br>Rate: %{y:.1f}%<br>n = %{customdata[0]} (%{customdata[1]} cases)<extra></extra>",
                )
            )
            fig.add_hline(y=base_rate_all * 100, line_dash="dot", line_color=RISK,
                          annotation_text="dataset average", annotation_position="top left")
            fig.update_yaxes(title="Depression rate (%)", rangemode="tozero")
            fig.update_layout(title=f"Depression rate by {label(driver).lower()} (95% CI)")
            show(style(fig), "overview_bar")
        with c2:
            counts = fdf[utils.TARGET].value_counts()
            fig = go.Figure(
                go.Pie(labels=counts.index, values=counts.values, hole=0.62,
                       marker=dict(colors=[COLOR_MAP[i] for i in counts.index]),
                       textinfo="percent", sort=False)
            )
            fig.update_layout(title="Class balance")
            show(style(fig), "overview_donut")

        c3, c4 = st.columns(2)
        with c3:
            fig = px.box(fdf, x=utils.TARGET, y="CGPA", color=utils.TARGET,
                         color_discrete_map=COLOR_MAP, points="outliers")
            fig.update_layout(title="CGPA by depression status", showlegend=False)
            fig.update_xaxes(title=None)
            show(style(fig), "overview_box")
        with c4:
            heat = (fdf.assign(_y=(fdf[utils.TARGET] == POS).astype(int))
                       .pivot_table(index="Health_condition", columns="Current_semester",
                                    values="_y", aggfunc="mean")
                       .reindex([h for h in HEALTH_ORDER if h in fdf["Health_condition"].unique()]))
            fig = px.imshow(heat * 100, aspect="auto", color_continuous_scale=["#E6F4EC", "#F8E2B4", RISK],
                            labels=dict(x="Semester", y="Health condition", color="Rate %"))
            fig.update_layout(title="Depression rate (%): health condition x semester")
            show(style(fig), "overview_heat")

# ----------------------------------------------------------------------------
# Risk assessment
# ----------------------------------------------------------------------------
with tab_risk:
    cats = {c: sorted(df[c].unique().tolist()) for c in cat_cols}
    cats["Health_condition"] = [h for h in HEALTH_ORDER if h in cats["Health_condition"]]

    form_col, out_col = st.columns([2, 3], gap="large")
    with form_col:
        st.markdown("#### Student profile")
        with st.form("predict_form"):
            gender = st.selectbox(label("Gender"), cats["Gender"])
            age = st.slider(label("Age"), age_lo, age_hi, int(df["Age"].median()))
            family = st.selectbox(label("Family_background"), cats["Family_background"])
            home = st.selectbox(label("Home_division"), cats["Home_division"])
            relationship = st.selectbox(label("Relationship_status"), cats["Relationship_status"])
            marital = st.selectbox(label("Marital_status"), cats["Marital_status"])
            living = st.selectbox(label("Living_style"), cats["Living_style"])
            friends = st.selectbox(label("friend_circle"), cats["friend_circle"])
            semester = st.slider(label("Current_semester"), sem_lo, sem_hi, int(df["Current_semester"].median()))
            cgpa = st.slider(label("CGPA"), float(df["CGPA"].min()), float(df["CGPA"].max()),
                             float(round(df["CGPA"].median(), 2)), step=0.01)
            health = st.selectbox(label("Health_condition"), cats["Health_condition"])
            cost = st.number_input(
                label("Cost_without_study"), min_value=0,
                max_value=int(df["Cost_without_study"].max() * 2),
                value=int(df["Cost_without_study"].median()), step=500,
            )
            submitted = st.form_submit_button("Estimate risk")

    with out_col:
        if not submitted:
            st.markdown(
                '<div class="callout"><b>Waiting for a profile</b>'
                "Fill in the form and select Estimate risk. You will get a risk gauge, the factors "
                "that moved the estimate, and how similar students in the dataset fared.</div>",
                unsafe_allow_html=True,
            )
        else:
            pipeline = get_pipeline()
            row = pd.DataFrame([{
                "Gender": gender, "Age": age, "Family_background": family,
                "Relationship_status": relationship, "Marital_status": marital,
                "Living_style": living, "Current_semester": semester, "CGPA": cgpa,
                "friend_circle": friends, "Health_condition": health,
                "Cost_without_study": cost, "Home_division": home,
            }])[utils.FEATURE_COLS]

            pos_idx = list(pipeline.classes_).index(POS)
            prob = float(pipeline.predict_proba(row)[0, pos_idx])
            band, css = risk_band(prob)

            st.markdown(
                f'<div class="verdict {css}">{band} estimated risk'
                f"<small>The model puts the probability at {prob:.1%}. "
                f"The dataset average is {base_rate_all:.1%}.</small></div>",
                unsafe_allow_html=True,
            )
            show(gauge(prob, base_rate_all), "risk_gauge")

            contrib = explain_prediction(pipeline, row)
            if contrib.empty:
                st.info("No feature contributions to display for this profile.")
            else:
                c = contrib.iloc[::-1]
                fig = go.Figure(
                    go.Bar(
                        x=c.values, y=c.index, orientation="h",
                        marker_color=[RISK if v > 0 else SAFE for v in c.values],
                        hovertemplate="%{y}<br>Log-odds shift: %{x:+.2f}<extra></extra>",
                    )
                )
                fig.add_vline(x=0, line_color=MUTED, line_width=1)
                fig.update_xaxes(title="Shift in log-odds (left lowers risk, right raises it)")
                fig.update_layout(title="What moved this estimate")
                show(style(fig, 340), "risk_drivers")

            peers = df[(df["Gender"] == gender) & (df["Health_condition"] == health)]
            k = int((peers[utils.TARGET] == POS).sum())
            p, lo, hi = wilson_ci(k, len(peers))
            p1, p2, p3 = st.columns(3)
            p1.metric("Similar students", f"{len(peers):,}")
            p2.metric("Their depression rate", f"{p:.1%}")
            p3.metric("95% interval", f"{lo:.0%} to {hi:.0%}")
            st.caption(f"Similar means the same gender ({gender}) and health condition ({health}).")
            st.caption("Educational tool only. This is a statistical estimate, not a diagnosis.")

# ----------------------------------------------------------------------------
# Explorer
# ----------------------------------------------------------------------------
with tab_explore:
    if fdf.empty:
        st.info("No students match the current filters. Widen them in the sidebar.")
    else:
        feature = st.selectbox("Feature", utils.FEATURE_COLS, format_func=label, key="explore_feature")
        left, right = st.columns(2)

        if feature in cat_cols:
            order = HEALTH_ORDER if feature == "Health_condition" else None
            with left:
                fig = px.histogram(fdf, x=feature, color=utils.TARGET, barmode="group",
                                   color_discrete_map=COLOR_MAP,
                                   category_orders={feature: order} if order else None)
                fig.update_layout(title="Students per group")
                fig.update_xaxes(title=None)
                show(style(fig), "explore_count")
            t = rate_table(fdf, feature)
            t = t.sort_values("rate", ascending=False)
            with right:
                fig = go.Figure(go.Bar(
                    x=t["rate"] * 100, y=t["group"], orientation="h", marker_color=BLUE,
                    error_x=dict(type="data", symmetric=False, array=(t["hi"] - t["rate"]) * 100,
                                 arrayminus=(t["rate"] - t["lo"]) * 100, color=MUTED),
                    customdata=np.c_[t["n"]],
                    hovertemplate="%{y}<br>%{x:.1f}% (n = %{customdata[0]})<extra></extra>",
                ))
                fig.update_yaxes(autorange="reversed")
                fig.update_xaxes(title="Depression rate (%)", rangemode="tozero")
                fig.update_layout(title="Depression rate with 95% interval")
                show(style(fig), "explore_rate")
            tbl = t.rename(columns={"group": label(feature), "n": "Students", "cases": "Cases",
                                    "rate": "Rate", "lo": "CI low", "hi": "CI high"})
            for c in ("Rate", "CI low", "CI high"):
                tbl[c] = tbl[c].map("{:.1%}".format)
            st.dataframe(tbl, hide_index=True, use_container_width=True)
        else:
            with left:
                fig = px.histogram(fdf, x=feature, color=utils.TARGET, barmode="overlay",
                                   opacity=0.65, marginal="box", color_discrete_map=COLOR_MAP)
                fig.update_layout(title=f"Distribution of {label(feature).lower()}")
                show(style(fig, 400), "explore_hist")
            with right:
                binned = fdf.assign(bin=pd.qcut(fdf[feature], q=6, duplicates="drop"))
                t = rate_table(binned, "bin")
                fig = go.Figure(go.Scatter(
                    x=t["group"], y=t["rate"] * 100, mode="lines+markers",
                    line=dict(color=BLUE, width=2), marker=dict(size=8),
                    error_y=dict(type="data", symmetric=False, array=(t["hi"] - t["rate"]) * 100,
                                 arrayminus=(t["rate"] - t["lo"]) * 100, color=MUTED),
                    customdata=np.c_[t["n"]],
                    hovertemplate="%{x}<br>%{y:.1f}% (n = %{customdata[0]})<extra></extra>",
                ))
                fig.update_yaxes(title="Depression rate (%)", rangemode="tozero")
                fig.update_xaxes(title=f"{label(feature)} (quantile bins)")
                fig.update_layout(title="Depression rate across quantile bins")
                show(style(fig, 400), "explore_trend")

        with st.expander("Filtered data"):
            st.dataframe(fdf, use_container_width=True)
            st.download_button("Download filtered CSV", fdf.to_csv(index=False).encode(),
                               "students_filtered.csv", "text/csv")

# ----------------------------------------------------------------------------
# Model performance
# ----------------------------------------------------------------------------
with tab_perf:
    metrics = get_metrics()
    report = metrics["report"]
    st.caption(f"Held-out test set. Trained on {metrics['n_train']:,} rows, tested on {metrics['n_test']:,} rows.")

    a, b, c, d, e = st.columns(5)
    a.metric("Accuracy", f"{report['accuracy']:.1%}")
    b.metric("Precision", f"{report[POS]['precision']:.1%}")
    c.metric("Recall", f"{report[POS]['recall']:.1%}")
    d.metric("F1", f"{report[POS]['f1-score']:.1%}")
    e.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
    st.caption(f"Precision, recall and F1 are for the positive class ({POS}).")

    left, right = st.columns(2)
    with left:
        cm = np.array(metrics["confusion_matrix"])
        norm = cm / cm.sum(axis=1, keepdims=True)
        text = [[f"{cm[i, j]}<br>{norm[i, j]:.0%} of actual" for j in range(cm.shape[1])] for i in range(cm.shape[0])]
        fig = go.Figure(go.Heatmap(
            z=norm, x=metrics["classes"], y=metrics["classes"], text=text, texttemplate="%{text}",
            colorscale=[[0, "#FFFFFF"], [1, BLUE]], showscale=False, zmin=0, zmax=1,
            hovertemplate="Actual %{y}, predicted %{x}<extra></extra>",
        ))
        fig.update_yaxes(title="Actual", autorange="reversed")
        fig.update_xaxes(title="Predicted")
        fig.update_layout(title="Confusion matrix (row-normalised)")
        show(style(fig, 380), "perf_cm")
    with right:
        rep = pd.DataFrame(report).T.drop(index="accuracy", errors="ignore")
        rep["support"] = rep["support"].astype(int)
        st.markdown("**Classification report**")
        st.dataframe(rep.round(3), use_container_width=True)

    coefs = pd.Series(metrics["coefficients"])
    coefs.index = [i.split("__", 1)[-1].replace("_", " ") for i in coefs.index]
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(12).iloc[::-1]
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h",
                               marker_color=[RISK if v > 0 else SAFE for v in top.values]))
        fig.add_vline(x=0, line_color=MUTED, line_width=1)
        fig.update_xaxes(title="Coefficient (positive raises risk)")
        fig.update_layout(title="Top 12 coefficients")
        show(style(fig, 420), "perf_coef")
    with c2:
        odds = np.exp(top)
        fig = go.Figure(go.Bar(x=odds.values - 1, y=odds.index, orientation="h",
                               marker_color=[RISK if v > 1 else SAFE for v in odds.values],
                               customdata=odds.values,
                               hovertemplate="%{y}<br>Odds ratio: %{customdata:.2f}<extra></extra>"))
        fig.add_vline(x=0, line_color=MUTED, line_width=1)
        fig.update_xaxes(title="Change in odds per 1 SD (or vs. baseline category)", tickformat=".0%")
        fig.update_layout(title="Same features as odds change")
        show(style(fig, 420), "perf_odds")

# ----------------------------------------------------------------------------
# Methodology
# ----------------------------------------------------------------------------
with tab_method:
    st.markdown("#### Pipeline")
    steps = pd.DataFrame(
        [
            ("1. Data", f"{len(df):,} survey responses, {len(utils.FEATURE_COLS)} features, one binary target"),
            ("2. Split", "Train/test split held out before any resampling"),
            ("3. Imputation", "Median for numeric columns, most frequent for categorical"),
            ("4. Encoding", "One-hot encoding for categories, StandardScaler for numeric"),
            ("5. Imbalance", "SMOTE on the training fold only, so no synthetic rows reach the test set"),
            ("6. Model", "Logistic regression inside a single scikit-learn pipeline"),
            ("7. Evaluation", "Confusion matrix, precision, recall, F1, ROC AUC on the held-out set"),
            ("8. Serving", "Pipeline persisted with Joblib, served through Streamlit"),
        ],
        columns=["Stage", "Detail"],
    )
    st.dataframe(steps, hide_index=True, use_container_width=True)

    m1, m2 = st.columns(2)
    with m1:
        st.markdown("#### Data dictionary")
        dd = pd.DataFrame({
            "Feature": [label(c) for c in utils.FEATURE_COLS],
            "Column": utils.FEATURE_COLS,
            "Type": ["Categorical" if c in cat_cols else "Numeric" for c in utils.FEATURE_COLS],
            "Distinct values": [df[c].nunique() for c in utils.FEATURE_COLS],
            "Missing": [int(df[c].isna().sum()) for c in utils.FEATURE_COLS],
        })
        st.dataframe(dd, hide_index=True, use_container_width=True)
    with m2:
        st.markdown("#### How to read the outputs")
        st.markdown(
            """
- **Probability** is the model's estimate, not a clinical measure. Risk bands are Low below 33%, Moderate 33 to 66%, High above 66%.
- **Drivers chart** shows coefficient times scaled value for this one profile, in log-odds. It explains the model, not the person.
- **Confidence intervals** are 95% Wilson intervals. Wide bars mean small groups, so treat those rates cautiously.
- **Similar students** are matched on gender and health condition only.
"""
        )

    st.markdown("#### Limitations")
    st.markdown(
        """
- The data is a self-reported survey, so it carries selection and reporting bias. Results may not transfer to other institutions or countries.
- Associations in the data are not causes. A coefficient says how the model uses a feature, not why a student is depressed.
- SMOTE changes the training class balance, so predicted probabilities are not calibrated to real-world prevalence. Treat them as scores for ranking.
- Features such as gender, family background and home division can encode bias. Any real use would need a fairness audit by subgroup.
- This is an educational project and must not be used to make decisions about individuals.
"""
    )
