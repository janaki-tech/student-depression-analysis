"""Student Depression Risk - card-grid analytics dashboard (Streamlit + Plotly).

Run:  streamlit run app.py
Needs: streamlit>=1.29 pandas numpy plotly scikit-learn imbalanced-learn joblib
"""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import utils

st.set_page_config(page_title="Student Depression Risk", page_icon="🧠", layout="wide")

GREEN, DARK, LIGHT = "#3DAE6B", "#1F5A33", "#B8E0C6"
RED, AMBER, GREY, INK, MUTED = "#D64045", "#E6B800", "#B9B9B9", "#2B2F36", "#6B7280"
HEALTH_ORDER = ["Good", "Normal", "Abnormal", "Critical"]
POS = utils.POSITIVE_LABEL

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Raleway:wght@400;500;600;700&display=swap');
html, body, [class*="css"] {{font-family: 'Raleway', sans-serif; color: {INK};}}
.stApp {{background: #EDEEF0;}}
.block-container {{padding-top: 1.2rem; max-width: 1250px;}}
#MainMenu, footer {{visibility: hidden;}}
[data-testid="stVerticalBlockBorderWrapper"] {{background: #fff; border: none !important; border-radius: 6px;}}
section[data-testid="stSidebar"] {{background: #fff;}}

.ct {{text-align: center; font-size: 1.15rem; font-weight: 600; margin: .2rem 0 .6rem 0;}}
.steps {{display: flex; align-items: stretch; padding: .4rem 0;}}
.step {{flex: 1; text-align: center; border-right: 1px solid #E8E8E8; padding: 0 .4rem;}}
.step:last-child {{border-right: none;}}
.step .t {{font-size: 1.1rem; font-weight: 600; margin-bottom: .6rem;}}
.step .c {{font-size: .75rem; color: {MUTED}; margin-top: .4rem;}}
.check {{width: 56px; height: 56px; border-radius: 50%; background: {GREEN}; color: #fff;
        font-size: 30px; display: flex; align-items: center; justify-content: center; margin: auto;}}
.ring {{width: 66px; height: 66px; border-radius: 50%; margin: auto; display: flex;
        align-items: center; justify-content: center;
        background: conic-gradient({GREEN} calc(var(--p) * 1%), #E6E6E6 0);}}
.ring span {{width: 50px; height: 50px; border-radius: 50%; background: #fff; display: flex;
        align-items: center; justify-content: center; font-weight: 700; font-size: .85rem;}}
.pbar {{height: 9px; border-radius: 5px; background: #E6E6E6; margin: .2rem 0 .8rem 0;}}
.pbar div {{height: 9px; border-radius: 5px; background: {GREEN};}}

.hero {{background: {LIGHT}; border-radius: 6px; padding: 1.3rem 1rem; height: 100%; text-align: center;}}
.hero .t {{font-size: 1.2rem; font-weight: 500;}}
.hero .big {{font-size: 2.6rem; font-weight: 700; margin: .5rem 0 .2rem 0;}}
.hero .s {{font-size: .9rem;}}

.big-n {{margin: .35rem 0;}}
.big-n span {{color: {MUTED}; font-size: .85rem; margin-right: .6rem;}}
.big-n b {{font-size: 1.45rem; float: right;}}
.big-n::after {{content: ""; display: block; clear: both;}}

table.dt {{width: 100%; border-collapse: collapse; font-size: .85rem;}}
table.dt th {{background: #EDEEF0; font-weight: 600; padding: .4rem .5rem; border: 2px solid #fff;}}
table.dt td {{padding: .5rem; text-align: center; border-bottom: 1px solid #F0F0F0;}}
.dot {{display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: .4rem;}}
.mini {{display: inline-block; width: 60%; height: 8px; border-radius: 4px; background: #E6E6E6; vertical-align: middle;}}
.mini div {{height: 8px; border-radius: 4px;}}

div[data-testid="stMetric"] {{background: #fff; border-radius: 6px; border-left: 4px solid {GREEN}; padding: 10px 14px;}}
div[data-testid="stMetric"] label p {{color: {MUTED}; font-size: .8rem;}}
button[data-baseweb="tab"] {{font-weight: 600;}}
div[data-testid="stFormSubmitButton"] > button {{background: {GREEN}; color: #fff; border: none; font-weight: 600; width: 100%;}}
div[data-testid="stFormSubmitButton"] > button:hover {{background: {DARK}; color: #fff;}}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Loaders and helpers
# ---------------------------------------------------------------------------
@st.cache_data
def get_data() -> pd.DataFrame:
    return utils.load_data()


@st.cache_resource(show_spinner=False)
def get_pipeline():
    if not utils.MODEL_PATH.exists():
        with st.spinner("No saved model found - training one now (about a minute)..."):
            from train_model import train
            train()
    return utils.load_pipeline()


@st.cache_data
def get_metrics() -> dict:
    get_pipeline()
    return json.loads(utils.METRICS_PATH.read_text())


def label(c: str) -> str:
    return utils.LABELS.get(c, c.replace("_", " "))


def title(t: str):
    st.markdown(f'<div class="ct">{t}</div>', unsafe_allow_html=True)


def show(fig, key):
    st.plotly_chart(fig, use_container_width=True, key=key, config={"displaylogo": False})


def style(fig, h=330):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="white",
                      plot_bgcolor="white", font=dict(family="Raleway, sans-serif", color=INK, size=12),
                      legend=dict(orientation="h", y=1.08, x=1, xanchor="right", title=None))
    fig.update_xaxes(gridcolor="#F0F0F0", linecolor="#DDD", zeroline=False)
    fig.update_yaxes(gridcolor="#F0F0F0", linecolor="#DDD", zeroline=False)
    return fig


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def rate_table(frame, by):
    rows = []
    for key, g in frame.groupby(by, observed=True):
        k = int((g[utils.TARGET] == POS).sum())
        p, lo, hi = wilson(k, len(g))
        rows.append({"group": str(key), "n": len(g), "cases": k, "rate": p, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def risk_band(p):
    return ("Low", SAFE_BG) if p < 0.33 else (("Moderate", "#FCF1DC") if p < 0.66 else ("High", "#FBE7E9"))


SAFE_BG = "#E6F4EC"


def explain(pipeline, row, top_n=8):
    pre, clf = pipeline.named_steps["preprocessor"], pipeline.named_steps["classifier"]
    X = pre.transform(row)
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    names = [n.split("__", 1)[-1].replace("_", " ") for n in pre.get_feature_names_out()]
    coefs = clf.coef_[0] * (-1 if list(pipeline.classes_).index(POS) == 0 else 1)
    s = pd.Series(X[0] * coefs, index=names)
    s = s[s != 0]
    return s.reindex(s.abs().sort_values(ascending=False).index).head(top_n)


def ring(pct, text):
    return f'<div class="ring" style="--p:{pct:.0f}"><span>{text}</span></div>'


def gauge(prob, base):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=prob * 100,
        number={"suffix": "%", "font": {"size": 44}},
        delta={"reference": base * 100, "suffix": " pts vs dataset",
               "increasing": {"color": RED}, "decreasing": {"color": GREEN}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": INK, "thickness": 0.22}, "borderwidth": 0,
               "steps": [{"range": [0, 33], "color": "#CFEBDC"}, {"range": [33, 66], "color": "#F8E2B4"},
                         {"range": [66, 100], "color": "#F1B9BE"}],
               "threshold": {"line": {"color": DARK, "width": 3}, "thickness": 0.85, "value": base * 100}}))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=0), paper_bgcolor="white")
    return fig


# ---------------------------------------------------------------------------
# Data and sidebar filters
# ---------------------------------------------------------------------------
df = get_data()
cat_cols = list(utils.CATEGORICAL_COLS)
base_all = (df[utils.TARGET] == POS).mean()
age_lo, age_hi = int(df["Age"].min()), int(df["Age"].max())
sem_lo, sem_hi = int(df["Current_semester"].min()), int(df["Current_semester"].max())
health_opts = [h for h in HEALTH_ORDER if h in df["Health_condition"].unique()]

with st.sidebar:
    st.markdown("### Filters")
    sel_g = st.multiselect(label("Gender"), sorted(df["Gender"].unique()), default=sorted(df["Gender"].unique()))
    sel_a = st.slider(label("Age"), age_lo, age_hi, (age_lo, age_hi))
    sel_s = st.slider(label("Current_semester"), sem_lo, sem_hi, (sem_lo, sem_hi))
    sel_h = st.multiselect(label("Health_condition"), health_opts, default=health_opts)
    st.divider()
    st.warning("Student ML project, **not a medical or diagnostic tool**. If you or someone you know "
               "is struggling, please talk to a doctor, counsellor or someone you trust.")
    st.markdown("**Janaki Kulkarni**  \n[GitHub repository](https://github.com/janaki-tech/student-depression-analysis)")

fdf = df[df["Gender"].isin(sel_g) & df["Age"].between(*sel_a)
         & df["Current_semester"].between(*sel_s) & df["Health_condition"].isin(sel_h)]

tab_dash, tab_risk, tab_explore, tab_perf, tab_method = st.tabs(
    ["Dashboard", "Risk predictor", "Explorer", "Model performance", "Methodology"])

# ---------------------------------------------------------------------------
# Dashboard (card grid)
# ---------------------------------------------------------------------------
with tab_dash:
    if fdf.empty:
        st.info("No students match the current filters. Widen them in the sidebar.")
    else:
        m = get_metrics()
        rep = m["report"]
        n = len(fdf)
        cases = int((fdf[utils.TARGET] == POS).sum())
        rate = cases / n
        diff = (rate - base_all) * 100
        complete = (1 - df[utils.FEATURE_COLS].isna().mean().mean()) * 100
        rec = rep[POS]["recall"] * 100

        # Row 1: pipeline status strip + highlight card
        r1a, r1b = st.columns([4, 1.3])
        with r1a:
            with st.container(border=True):
                st.markdown(
                    f'<div class="pbar"><div style="width:100%"></div></div>'
                    f'<div class="steps">'
                    f'<div class="step"><div class="t">Data</div>{ring(complete, f"{complete:.0f}%")}<div class="c">Complete</div></div>'
                    f'<div class="step"><div class="t">Preprocessing</div><div class="check">✓</div><div class="c">Completed</div></div>'
                    f'<div class="step"><div class="t">Model</div>{ring(rec, f"{rec:.0f}%")}<div class="c">Recall</div></div>'
                    f'<div class="step"><div class="t">Deployment</div><div class="check">✓</div><div class="c">Live</div></div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
        with r1b:
            arrow = "▲" if diff > 0 else "▼"
            st.markdown(
                f'<div class="hero"><div class="t">Depression rate<br>in view</div>'
                f'<div class="big">{rate:.1%}</div>'
                f'<div class="s">{arrow} {abs(diff):.1f} pts vs dataset ({base_all:.1%})</div></div>',
                unsafe_allow_html=True,
            )

        # Row 2: cohort summary + highest-risk groups
        r2a, r2b = st.columns(2)
        with r2a:
            with st.container(border=True):
                title("Cohort summary")
                ca, cb = st.columns([1, 1])
                with ca:
                    fig = go.Figure(go.Bar(x=["Total", "Depressed", "Not depressed"], y=[n, cases, n - cases],
                                           marker_color=[INK, GREEN, GREY],
                                           text=[n, cases, n - cases], textposition="outside"))
                    fig.update_yaxes(visible=False)
                    show(style(fig, 260), "dash_cohort")
                with cb:
                    col = RED if diff > 0 else GREEN
                    st.markdown(
                        f'<div class="big-n"><span>Students in view</span><b>{n:,}</b></div>'
                        f'<div class="big-n"><span>Depression cases</span><b>{cases:,}</b></div>'
                        f'<div class="big-n"><span>Average CGPA</span><b>{fdf["CGPA"].mean():.2f}</b></div>'
                        f'<div class="big-n"><span>Currently</span><b style="color:{col}">{abs(diff):.1f} pts</b></div>'
                        f'<div style="text-align:right;color:{col};font-size:.8rem">{"above" if diff > 0 else "below"} dataset average</div>',
                        unsafe_allow_html=True,
                    )
        with r2b:
            with st.container(border=True):
                title("Highest-risk groups")
                rows = []
                for c in cat_cols:
                    t = rate_table(fdf, c)
                    for _, r in t[t["n"] >= 20].iterrows():
                        rows.append((label(c), r["group"], r["rate"], int(r["n"])))
                rows = sorted(rows, key=lambda x: -x[2])[:5]
                body = ""
                for feat, grp, rt, cnt in rows:
                    dot = RED if rt >= rate + 0.15 else (AMBER if rt >= rate + 0.05 else GREEN)
                    body += (f'<tr><td><span class="dot" style="background:{dot}"></span><b style="color:{dot}">{rt:.0%}</b></td>'
                             f"<td>{grp}</td><td>{feat}</td><td>{cnt}</td></tr>")
                st.markdown(
                    f'<table class="dt"><tr><th>Rate</th><th>Group</th><th>Feature</th><th>Students</th></tr>{body}</table>'
                    f'<div style="color:{MUTED};font-size:.75rem;margin-top:.5rem">Groups with at least 20 students. '
                    f"Dot colour is relative to the rate in view.</div>",
                    unsafe_allow_html=True,
                )

        # Row 3: rate by group + model drivers
        r3a, r3b = st.columns(2)
        with r3a:
            with st.container(border=True):
                title("Depression rate by group")
                drv = st.selectbox("Group by", cat_cols, format_func=label, key="dash_driver",
                                   label_visibility="collapsed")
                t = rate_table(fdf, drv)
                if drv == "Health_condition":
                    t["group"] = pd.Categorical(t["group"], HEALTH_ORDER, ordered=True)
                    t = t.sort_values("group")
                else:
                    t = t.sort_values("rate", ascending=False)
                fig = go.Figure(go.Bar(x=t["group"].astype(str), y=t["rate"] * 100, marker_color=DARK,
                                       text=[f"{v:.0%}" for v in t["rate"]], textposition="outside",
                                       customdata=t["n"], hovertemplate="%{x}<br>%{y:.1f}% (n = %{customdata})<extra></extra>"))
                fig.update_yaxes(visible=False, range=[0, max(t["rate"].max() * 130, 10)])
                show(style(fig, 300), "dash_rate")
        with r3b:
            with st.container(border=True):
                title("Top model drivers")
                co = pd.Series(m["coefficients"])
                co.index = [i.split("__", 1)[-1].replace("_", " ") for i in co.index]
                top = co.reindex(co.abs().sort_values(ascending=False).index).head(6)
                mx = top.abs().max() or 1
                body = ""
                for name, v in top.items():
                    colr = RED if v > 0 else GREEN
                    w = abs(v) / mx * 100
                    body += (f'<tr><td style="text-align:left">{name}</td><td style="color:{colr}">{"raises" if v > 0 else "lowers"}</td>'
                             f'<td><span class="mini"><div style="width:{w:.0f}%;background:{colr}"></div></span> {w:.0f}%</td></tr>')
                st.markdown(
                    f'<table class="dt"><tr><th>Feature</th><th>Effect</th><th>Influence</th></tr>{body}</table>'
                    f'<div style="color:{MUTED};font-size:.75rem;margin-top:.5rem">Influence is relative to the strongest coefficient.</div>',
                    unsafe_allow_html=True,
                )

# ---------------------------------------------------------------------------
# Risk predictor
# ---------------------------------------------------------------------------
with tab_risk:
    cats = {c: sorted(df[c].unique().tolist()) for c in cat_cols}
    cats["Health_condition"] = health_opts
    fcol, ocol = st.columns([2, 3], gap="large")
    with fcol:
        with st.container(border=True):
            title("Student profile")
            with st.form("predict_form"):
                gender = st.selectbox(label("Gender"), cats["Gender"])
                age = st.slider(label("Age"), age_lo, age_hi, int(df["Age"].median()))
                family = st.selectbox(label("Family_background"), cats["Family_background"])
                home = st.selectbox(label("Home_division"), cats["Home_division"])
                rel = st.selectbox(label("Relationship_status"), cats["Relationship_status"])
                marital = st.selectbox(label("Marital_status"), cats["Marital_status"])
                living = st.selectbox(label("Living_style"), cats["Living_style"])
                friends = st.selectbox(label("friend_circle"), cats["friend_circle"])
                sem = st.slider(label("Current_semester"), sem_lo, sem_hi, int(df["Current_semester"].median()))
                cgpa = st.slider(label("CGPA"), float(df["CGPA"].min()), float(df["CGPA"].max()),
                                 float(round(df["CGPA"].median(), 2)), step=0.01)
                health = st.selectbox(label("Health_condition"), cats["Health_condition"])
                cost = st.number_input(label("Cost_without_study"), min_value=0,
                                       max_value=int(df["Cost_without_study"].max() * 2),
                                       value=int(df["Cost_without_study"].median()), step=500)
                go_btn = st.form_submit_button("Estimate risk")
    with ocol:
        with st.container(border=True):
            title("Risk estimate")
            if not go_btn:
                st.info("Fill in the profile and select Estimate risk to see the gauge, the drivers and similar students.")
            else:
                pipe = get_pipeline()
                row = pd.DataFrame([{
                    "Gender": gender, "Age": age, "Family_background": family, "Relationship_status": rel,
                    "Marital_status": marital, "Living_style": living, "Current_semester": sem, "CGPA": cgpa,
                    "friend_circle": friends, "Health_condition": health, "Cost_without_study": cost,
                    "Home_division": home}])[utils.FEATURE_COLS]
                prob = float(pipe.predict_proba(row)[0, list(pipe.classes_).index(POS)])
                band, bg = risk_band(prob)
                st.markdown(f'<div style="background:{bg};border-radius:6px;padding:.7rem 1rem;font-weight:600">'
                            f"{band} estimated risk · {prob:.1%} model probability</div>", unsafe_allow_html=True)
                show(gauge(prob, base_all), "risk_gauge")
                c = explain(pipe, row).iloc[::-1]
                if not c.empty:
                    fig = go.Figure(go.Bar(x=c.values, y=c.index, orientation="h",
                                           marker_color=[RED if v > 0 else GREEN for v in c.values]))
                    fig.add_vline(x=0, line_color=MUTED, line_width=1)
                    fig.update_xaxes(title="Shift in log-odds (left lowers risk, right raises it)")
                    st.markdown("**What moved this estimate**")
                    show(style(fig, 320), "risk_drivers")
                peers = df[(df["Gender"] == gender) & (df["Health_condition"] == health)]
                p, lo, hi = wilson(int((peers[utils.TARGET] == POS).sum()), len(peers))
                a, b, d = st.columns(3)
                a.metric("Similar students", f"{len(peers):,}")
                b.metric("Their rate", f"{p:.1%}")
                d.metric("95% interval", f"{lo:.0%} to {hi:.0%}")
                st.caption(f"Similar = same gender ({gender}) and health condition ({health}). "
                           "Educational estimate, not a diagnosis.")

# ---------------------------------------------------------------------------
# Explorer
# ---------------------------------------------------------------------------
with tab_explore:
    if fdf.empty:
        st.info("No students match the current filters.")
    else:
        feat = st.selectbox("Feature", utils.FEATURE_COLS, format_func=label, key="explore_feature")
        cmap = {v: (RED if v == POS else GREEN) for v in df[utils.TARGET].unique()}
        el, er = st.columns(2)
        with el:
            with st.container(border=True):
                title("Distribution")
                if feat in cat_cols:
                    fig = px.histogram(fdf, x=feat, color=utils.TARGET, barmode="group", color_discrete_map=cmap,
                                       category_orders={feat: HEALTH_ORDER} if feat == "Health_condition" else None)
                else:
                    fig = px.histogram(fdf, x=feat, color=utils.TARGET, barmode="overlay", opacity=0.65,
                                       marginal="box", color_discrete_map=cmap)
                show(style(fig, 380), "explore_dist")
        with er:
            with st.container(border=True):
                title("Depression rate (95% interval)")
                src = fdf if feat in cat_cols else fdf.assign(**{feat: pd.qcut(fdf[feat], 6, duplicates="drop")})
                t = rate_table(src, feat)
                fig = go.Figure(go.Scatter(
                    x=t["group"], y=t["rate"] * 100, mode="markers+lines" if feat not in cat_cols else "markers",
                    marker=dict(size=10, color=DARK), line=dict(color=DARK),
                    error_y=dict(type="data", symmetric=False, array=(t["hi"] - t["rate"]) * 100,
                                 arrayminus=(t["rate"] - t["lo"]) * 100, color=MUTED),
                    customdata=t["n"], hovertemplate="%{x}<br>%{y:.1f}% (n = %{customdata})<extra></extra>"))
                fig.update_yaxes(title="Rate (%)", rangemode="tozero")
                show(style(fig, 380), "explore_rate")
        with st.expander("Filtered data"):
            st.dataframe(fdf, use_container_width=True)
            st.download_button("Download filtered CSV", fdf.to_csv(index=False).encode(), "students_filtered.csv", "text/csv")

# ---------------------------------------------------------------------------
# Model performance
# ---------------------------------------------------------------------------
with tab_perf:
    m = get_metrics()
    rep = m["report"]
    st.caption(f"Held-out test set. Trained on {m['n_train']:,} rows, tested on {m['n_test']:,} rows. "
               f"Precision, recall and F1 are for the positive class ({POS}).")
    k = st.columns(5)
    for c, (nm, v) in zip(k, [("Accuracy", f"{rep['accuracy']:.1%}"), ("Precision", f"{rep[POS]['precision']:.1%}"),
                              ("Recall", f"{rep[POS]['recall']:.1%}"), ("F1", f"{rep[POS]['f1-score']:.1%}"),
                              ("ROC AUC", f"{m['roc_auc']:.3f}")]):
        c.metric(nm, v)
    pl, pr = st.columns(2)
    with pl:
        with st.container(border=True):
            title("Confusion matrix")
            cm = np.array(m["confusion_matrix"])
            norm = cm / cm.sum(axis=1, keepdims=True)
            txt = [[f"{cm[i, j]}<br>{norm[i, j]:.0%}" for j in range(cm.shape[1])] for i in range(cm.shape[0])]
            fig = go.Figure(go.Heatmap(z=norm, x=m["classes"], y=m["classes"], text=txt, texttemplate="%{text}",
                                       colorscale=[[0, "#FFFFFF"], [1, GREEN]], showscale=False, zmin=0, zmax=1))
            fig.update_yaxes(title="Actual", autorange="reversed")
            fig.update_xaxes(title="Predicted")
            show(style(fig, 360), "perf_cm")
    with pr:
        with st.container(border=True):
            title("Top coefficients")
            co = pd.Series(m["coefficients"])
            co.index = [i.split("__", 1)[-1].replace("_", " ") for i in co.index]
            top = co.reindex(co.abs().sort_values(ascending=False).index).head(12).iloc[::-1]
            fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h",
                                   marker_color=[RED if v > 0 else GREEN for v in top.values]))
            fig.add_vline(x=0, line_color=MUTED, line_width=1)
            fig.update_xaxes(title="Coefficient (positive raises risk)")
            show(style(fig, 360), "perf_coef")
    with st.container(border=True):
        title("Classification report")
        r = pd.DataFrame(rep).T.drop(index="accuracy", errors="ignore")
        r["support"] = r["support"].astype(int)
        st.dataframe(r.round(3), use_container_width=True)

# ---------------------------------------------------------------------------
# Methodology
# ---------------------------------------------------------------------------
with tab_method:
    ml, mr = st.columns(2)
    with ml:
        with st.container(border=True):
            title("Pipeline")
            st.dataframe(pd.DataFrame([
                ("Data", f"{len(df):,} survey rows, {len(utils.FEATURE_COLS)} features, 1 binary target"),
                ("Split", "Train/test split before any resampling"),
                ("Imputation", "Median (numeric), most frequent (categorical)"),
                ("Encoding", "One-hot for categories, StandardScaler for numeric"),
                ("Imbalance", "SMOTE on the training fold only"),
                ("Model", "Logistic regression in one scikit-learn pipeline"),
                ("Evaluation", "Confusion matrix, precision, recall, F1, ROC AUC"),
                ("Serving", "Joblib pipeline served with Streamlit"),
            ], columns=["Stage", "Detail"]), hide_index=True, use_container_width=True)
    with mr:
        with st.container(border=True):
            title("Data dictionary")
            st.dataframe(pd.DataFrame({
                "Feature": [label(c) for c in utils.FEATURE_COLS],
                "Type": ["Categorical" if c in cat_cols else "Numeric" for c in utils.FEATURE_COLS],
                "Distinct": [df[c].nunique() for c in utils.FEATURE_COLS],
                "Missing": [int(df[c].isna().sum()) for c in utils.FEATURE_COLS],
            }), hide_index=True, use_container_width=True)
    with st.container(border=True):
        title("Limitations")
        st.markdown(
            "- Self-reported survey data carries selection and reporting bias, so results may not transfer elsewhere.\n"
            "- Coefficients describe how the model uses a feature, not why a student is depressed.\n"
            "- SMOTE shifts the training class balance, so probabilities are scores for ranking, not true prevalence.\n"
            "- Gender, family background and home division can encode bias. Real use would need a subgroup fairness audit.\n"
            "- Educational project only. It must not be used to make decisions about individuals."
        )
