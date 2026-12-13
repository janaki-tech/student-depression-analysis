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
