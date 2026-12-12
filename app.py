"""
app.py
======
FraudLens — AI-Powered Transaction Risk Intelligence Platform.

Minimalist dark SaaS aesthetic (#09090B / #111114 / #19191E) backed by
genuine scikit-learn Logistic Regression pipelines, vectorized threshold
simulation, batch CSV scoring, local & global explainability, and SQLite
analysis history persistence.
"""

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import re
from typing import Dict, Any, Tuple, List, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from data_utils import load_dataset, get_dataset_summary
from history_db import (
    init_db,
    save_analysis_record,
    list_analysis_records,
    get_analysis_record,
    get_history_summary,
    clear_analysis_history,
)
from model import (
    run_experiment,
    plot_confusion_matrices,
    plot_metrics_comparison_bar_chart,
    plot_pr_and_roc_curves,
    evaluate_at_threshold,
    compute_threshold_sweep,
    plot_threshold_precision_recall,
    plot_threshold_confusion_matrices,
    validate_and_prepare_batch_df,
    predict_batch_transactions,
    TRANSACTION_FEATURE_ORDER,
    validate_and_build_transaction_df,
    predict_transaction,
    explain_transaction_prediction,
    get_model_coefficients,
)
from icons import get_icon


# =========================================================================
# HTML RENDERING HELPER
# =========================================================================
def render_html(html_code: str) -> None:
    """Safely renders HTML/SVG without Markdown 4-space code block leaks."""
    clean_lines = [line.strip() for line in html_code.strip().split("\n") if line.strip()]
    st.markdown(" ".join(clean_lines), unsafe_allow_html=True)


# =========================================================================
# PAGE CONFIGURATION & SESSION STATE
# =========================================================================
st.set_page_config(
    page_title="FraudLens — AI Transaction Risk Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed",
)

VALID_PAGES = [
    "Overview",
    "Dataset Explorer",
    "Model Comparison",
    "Test a Transaction",
    "Batch Scanner",
    "Help",
]

if "current_page" not in st.session_state or st.session_state.current_page not in VALID_PAGES:
    st.session_state.current_page = "Overview"

init_db()


# =========================================================================
# MINIMALIST DARK SAAS DESIGN SYSTEM CSS
# =========================================================================
SAAS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-main: #09090B;
    --bg-secondary: #111114;
    --bg-card: #19191E;
    --bg-card-hover: #202026;
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.16);
    --text-primary: #F5F5F5;
    --text-secondary: #A1A1AA;
    --text-muted: #71717A;
    --accent-indigo: #818CF8;
    --accent-blue: #60A5FA;
    --accent-cyan: #67E8F9;
    --accent-lavender: #C4B5FD;
    --fraud-text: #F87171;
    --fraud-bg: rgba(248, 113, 113, 0.09);
    --fraud-border: rgba(248, 113, 113, 0.25);
    --legit-text: #4ADE80;
    --legit-bg: rgba(74, 222, 128, 0.09);
    --legit-border: rgba(74, 222, 128, 0.25);
    --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    --font-mono: 'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;
}

[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stHeader"],
#MainMenu,
footer {
    display: none !important;
    visibility: hidden !important;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: var(--bg-main) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-sans) !important;
    -webkit-font-smoothing: antialiased;
}

[data-testid="stAppViewContainer"] {
    background-image: radial-gradient(ellipse 70% 38% at 50% -6%, rgba(129, 140, 248, 0.09), transparent 70%) !important;
    background-repeat: no-repeat !important;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1180px !important;
    margin: 0 auto !important;
    padding: 1.2rem 2rem 4.5rem 2rem !important;
}

h1, h2, h3, h4, p, li, label, span, div {
    font-family: var(--font-sans);
}

.mono {
    font-family: var(--font-mono) !important;
    font-variant-numeric: tabular-nums;
}

/* --- Top Navigation Bar --- */
.nav-wrapper {
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 0.7rem;
    margin-bottom: 2.1rem;
}

.brand-lockup {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 6px 0;
}

.brand-mark {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: linear-gradient(135deg, rgba(147, 197, 253, 0.16), rgba(196, 181, 253, 0.18));
    border: 1px solid rgba(255, 255, 255, 0.12);
    display: inline-flex;
    align-items: center;
    justify-content: center;
}

.brand-name {
    font-size: 1.04rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--text-primary);
}

.brand-badge {
    font-size: 0.66rem;
    font-weight: 500;
    color: var(--text-secondary);
    background: var(--bg-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: 999px;
    padding: 2px 8px;
}

/* --- Primary & Secondary Buttons --- */
[data-testid="stMain"] [data-testid="stButton"] button[kind="primary"],
[data-testid="stMain"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"],
[data-testid="stFormSubmitButton"] button {
    background: #F5F5F5 !important;
    color: #09090B !important;
    border: 1px solid #F5F5F5 !important;
    border-radius: 10px !important;
    font-size: 0.87rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    padding: 0.54rem 1.1rem !important;
    min-height: 41px !important;
    box-shadow: none !important;
    transition: all 0.15s ease !important;
}

[data-testid="stMain"] [data-testid="stButton"] button[kind="primary"] *,
[data-testid="stMain"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] *,
[data-testid="stFormSubmitButton"] button * {
    color: #09090B !important;
}

[data-testid="stMain"] [data-testid="stButton"] button[kind="primary"]:hover,
[data-testid="stMain"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover,
[data-testid="stFormSubmitButton"] button:hover {
    background: #FFFFFF !important;
    border-color: #FFFFFF !important;
    transform: translateY(-1px);
}

[data-testid="stMain"] [data-testid="stButton"] button[kind="secondary"],
[data-testid="stMain"] [data-testid="stButton"] button[data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button {
    background: var(--bg-secondary) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    padding: 0.5rem 0.95rem !important;
    min-height: 40px !important;
    box-shadow: none !important;
    transition: all 0.15s ease !important;
}

[data-testid="stMain"] [data-testid="stButton"] button[kind="secondary"] *,
[data-testid="stMain"] [data-testid="stButton"] button[data-testid="stBaseButton-secondary"] *,
[data-testid="stDownloadButton"] button * {
    color: var(--text-primary) !important;
}

[data-testid="stMain"] [data-testid="stButton"] button[kind="secondary"]:hover,
[data-testid="stMain"] [data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stDownloadButton"] button:hover {
    background: var(--bg-card) !important;
    border-color: var(--border-strong) !important;
}

/* Top Navbar button overrides */
.st-key-top_navbar [data-testid="stButton"] button {
    border-radius: 8px !important;
    padding: 0.38rem 0.62rem !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    min-height: 34px !important;
    white-space: nowrap !important;
    transform: none !important;
}

.st-key-top_navbar [data-testid="stButton"] button[kind="primary"],
.st-key-top_navbar [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
    background: rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    color: var(--text-primary) !important;
    font-weight: 600 !important;
}

.st-key-top_navbar [data-testid="stButton"] button[kind="primary"] *,
.st-key-top_navbar [data-testid="stButton"] button[data-testid="stBaseButton-primary"] * {
    color: var(--text-primary) !important;
}

.st-key-top_navbar [data-testid="stButton"] button[kind="secondary"],
.st-key-top_navbar [data-testid="stButton"] button[data-testid="stBaseButton-secondary"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    color: var(--text-secondary) !important;
}

.st-key-top_navbar [data-testid="stButton"] button[kind="secondary"] *,
.st-key-top_navbar [data-testid="stButton"] button[data-testid="stBaseButton-secondary"] * {
    color: var(--text-secondary) !important;
}

.st-key-top_navbar [data-testid="stButton"] button[kind="secondary"]:hover,
.st-key-top_navbar [data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover {
    background: rgba(255, 255, 255, 0.05) !important;
    border-color: transparent !important;
}

.st-key-top_navbar [data-testid="stButton"] button[kind="secondary"]:hover *,
.st-key-top_navbar [data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover * {
    color: var(--text-primary) !important;
}

/* --- Pill chips --- */
.pill-row [data-testid="stButton"] button {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 999px !important;
    color: var(--text-secondary) !important;
    font-size: 0.77rem !important;
    font-weight: 500 !important;
    padding: 0.26rem 0.75rem !important;
    min-height: 31px !important;
}

.pill-row [data-testid="stButton"] button * {
    color: var(--text-secondary) !important;
}

.pill-row [data-testid="stButton"] button:hover {
    background: var(--bg-card) !important;
    border-color: var(--border-strong) !important;
}

.pill-row [data-testid="stButton"] button:hover * {
    color: var(--text-primary) !important;
}

/* --- Hero & Page Headers --- */
.hero-wrap {
    text-align: center;
    padding: 1.35rem 0 1.25rem 0;
    max-width: 780px;
    margin: 0 auto;
}

.hero-eyebrow {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 1rem;
}

.hero-title {
    font-size: clamp(2.4rem, 4.8vw, 4rem);
    font-weight: 700;
    line-height: 1.06;
    letter-spacing: -0.035em;
    color: var(--text-primary);
    margin: 0 0 1rem 0;
}

.hero-gradient-word {
    background: linear-gradient(120deg, #93C5FD 0%, #C4B5FD 50%, #67E8F9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-subtitle {
    font-size: 1.03rem;
    line-height: 1.6;
    color: var(--text-secondary);
    max-width: 610px;
    margin: 0 auto;
}

.page-header {
    padding: 0.35rem 0 1.35rem 0;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 1.7rem;
}

.page-eyebrow {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent-indigo);
    margin-bottom: 0.4rem;
}

.page-title {
    font-size: clamp(1.75rem, 3vw, 2.35rem);
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--text-primary);
    margin: 0 0 0.4rem 0;
    line-height: 1.15;
}

.page-subtitle {
    font-size: 0.95rem;
    color: var(--text-secondary);
    max-width: 740px;
    line-height: 1.55;
    margin: 0;
}

.section-heading {
    font-size: 1.15rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    margin: 0 0 0.3rem 0;
    display: flex;
    align-items: center;
    gap: 8px;
}

.section-caption {
    font-size: 0.87rem;
    color: var(--text-secondary);
    margin-bottom: 0.95rem;
    line-height: 1.5;
}

/* --- Cards --- */
.saas-card {
    background: var(--bg-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    transition: border-color 0.18s ease;
    height: 100%;
}

.saas-card:hover {
    border-color: var(--border-strong);
}

.saas-card-elevated {
    background: linear-gradient(180deg, rgba(25, 25, 30, 0.85) 0%, #111114 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 18px;
    padding: 1.55rem 1.7rem;
}

.saas-card-inner {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 1.05rem 1.15rem;
}

.saas-card-inner.tinted-blue {
    background: radial-gradient(circle at top right, rgba(96, 165, 250, 0.12), transparent 65%), var(--bg-card);
    border-color: rgba(96, 165, 250, 0.22);
}

.saas-card-inner.tinted-lavender {
    background: radial-gradient(circle at top right, rgba(167, 139, 250, 0.14), transparent 65%), var(--bg-card);
    border-color: rgba(167, 139, 250, 0.24);
}

.metric-label {
    font-size: 0.77rem;
    font-weight: 500;
    color: var(--text-secondary);
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.45rem;
}

.metric-value {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--text-primary);
    line-height: 1.15;
    margin-bottom: 0.28rem;
    font-variant-numeric: tabular-nums;
}

.metric-sub {
    font-size: 0.77rem;
    color: var(--text-muted);
}

.progress-track {
    width: 100%;
    height: 5px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.08);
    overflow: hidden;
    margin-top: 0.7rem;
}

.progress-fill-blue { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #60A5FA, #67E8F9); }
.progress-fill-lavender { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #818CF8, #C4B5FD); }
.progress-fill-fraud { height: 100%; border-radius: 999px; background: #F87171; }
.progress-fill-legit { height: 100%; border-radius: 999px; background: #4ADE80; }

/* --- Callouts & Status Pills --- */
.callout-box {
    background: var(--bg-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    margin: 0.7rem 0;
}

.callout-box.fraud { background: var(--fraud-bg); border-color: var(--fraud-border); }
.callout-box.legit { background: var(--legit-bg); border-color: var(--legit-border); }
.callout-box.info { background: rgba(96, 165, 250, 0.07); border-color: rgba(96, 165, 250, 0.22); }

.callout-title {
    font-size: 0.82rem;
    font-weight: 600;
    margin-bottom: 0.3rem;
    display: flex;
    align-items: center;
    gap: 7px;
}

.callout-body {
    font-size: 0.85rem;
    color: var(--text-secondary);
    line-height: 1.55;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.73rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    border: 1px solid var(--border-subtle);
    background: var(--bg-card);
    color: var(--text-secondary);
}

.status-pill.fraud { color: var(--fraud-text); background: var(--fraud-bg); border-color: var(--fraud-border); }
.status-pill.legit { color: var(--legit-text); background: var(--legit-bg); border-color: var(--legit-border); }
.status-pill.accent { color: var(--accent-lavender); background: rgba(167, 139, 250, 0.12); border-color: rgba(167, 139, 250, 0.28); }

/* --- Conversational Analysis Shell --- */
.chat-shell { max-width: 960px; margin: 0 auto; }

.user-msg-row { display: flex; justify-content: flex-end; margin: 0.75rem 0 1rem 0; }

.user-msg-bubble {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 16px 16px 4px 16px;
    padding: 0.78rem 1.05rem;
    max-width: 80%;
    color: var(--text-primary);
    font-size: 0.89rem;
    line-height: 1.5;
}

.assistant-report-card {
    background: var(--bg-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1.35rem 1.45rem;
    margin-bottom: 1.1rem;
}

.assistant-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    padding-bottom: 0.85rem;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 1rem;
}

.assistant-identity {
    display: flex;
    align-items: center;
    gap: 9px;
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--text-primary);
}

.assistant-avatar {
    width: 26px;
    height: 26px;
    border-radius: 8px;
    background: linear-gradient(135deg, rgba(129, 140, 248, 0.22), rgba(103, 232, 249, 0.18));
    border: 1px solid rgba(255, 255, 255, 0.12);
    display: inline-flex;
    align-items: center;
    justify-content: center;
}

.factor-row {
    display: grid;
    grid-template-columns: 76px 1fr 90px;
    align-items: center;
    gap: 12px;
    padding: 0.45rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.04);
    font-size: 0.82rem;
}

.factor-row:last-child { border-bottom: none; }

.factor-bar-bg {
    width: 100%;
    height: 6px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.06);
    overflow: hidden;
}

/* --- Streamlit Controls --- */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    background-color: var(--bg-secondary) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    font-size: 0.87rem !important;
    padding: 0.54rem 0.85rem !important;
}

[data-testid="stTextInput"] input:focus,
[data-testid="stNumberInput"] input:focus {
    border-color: var(--accent-indigo) !important;
    box-shadow: 0 0 0 2px rgba(129, 140, 248, 0.18) !important;
}

[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background-color: var(--bg-secondary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
}

[data-testid="stFileUploaderDropzone"] {
    background-color: var(--bg-secondary) !important;
    border: 1px dashed var(--border-strong) !important;
    border-radius: 14px !important;
}

[data-testid="stTextInput"] label p,
[data-testid="stNumberInput"] label p,
[data-testid="stSelectbox"] label p,
[data-testid="stSlider"] label p,
[data-testid="stRadio"] > label p {
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
}

div[role="radiogroup"] {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 8px !important;
}

div[role="radiogroup"] label[data-baseweb="radio"] {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    padding: 8px 14px !important;
    margin: 0 !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
}

div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child { display: none !important; }

div[role="radiogroup"] label[data-baseweb="radio"]:hover {
    border-color: var(--border-strong) !important;
    background: var(--bg-card) !important;
}

div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) {
    background: rgba(129, 140, 248, 0.14) !important;
    border-color: rgba(129, 140, 248, 0.45) !important;
}

div[role="radiogroup"] label[data-baseweb="radio"] [data-testid="stMarkdownContainer"] p {
    font-size: 0.83rem !important;
    color: var(--text-primary) !important;
    margin: 0 !important;
}

.st-key-tx_model_key div[role="radiogroup"] label[data-baseweb="radio"] { flex: 1 1 260px !important; }

[data-testid="stExpander"] {
    background-color: var(--bg-secondary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
}

[data-testid="stExpander"] summary {
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: var(--text-primary) !important;
}

[data-baseweb="tab-list"] {
    gap: 6px !important;
    border-bottom: 1px solid var(--border-subtle) !important;
}

[data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-secondary) !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    border-radius: 8px 8px 0 0 !important;
    padding: 8px 14px !important;
}

[data-baseweb="tab"][aria-selected="true"] { color: var(--text-primary) !important; }

[data-testid="stDataFrame"] {
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    overflow: hidden;
}

hr {
    border-color: var(--border-subtle) !important;
    margin: 1.75rem 0 !important;
}

@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"] { padding: 0.9rem 1rem 3rem 1rem !important; }
    .hero-title { font-size: 2.2rem !important; }
    .user-msg-bubble { max-width: 95%; }
    .factor-row { grid-template-columns: 62px 1fr 74px; }
}
</style>
"""

st.markdown(SAAS_CSS, unsafe_allow_html=True)


# =========================================================================
# CACHED DATA & MODEL PIPELINE LOADERS
# =========================================================================
@st.cache_data(show_spinner=False)
def get_cached_dataset() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Loads and caches the validated credit card dataset and summary."""
    df_loaded = load_dataset()
    summary_data = get_dataset_summary(df_loaded)
    return df_loaded, summary_data


@st.cache_resource(show_spinner=False)
def get_cached_experiment_results(df_data: pd.DataFrame) -> Dict[str, Any]:
    """Fits and caches both Standard and Balanced LR pipelines strictly on X_train."""
    return run_experiment(df_data)


try:
    with st.spinner("Loading dataset and initializing ML risk pipelines..."):
        df, summary = get_cached_dataset()
except Exception as e:
    icon_alert = get_icon("shield-alert", 22, "#F87171")
    render_html(
        f"""
        <div class="callout-box fraud" style="margin-top: 2rem;">
            <div class="callout-title" style="color: #F87171;">{icon_alert} Dataset Loading Error</div>
            <div class="callout-body">
                Unable to load transaction records from <code>data/creditcard.csv</code>.<br>
                Details: {str(e)}
            </div>
        </div>
        """
    )
    st.stop()


# =========================================================================
# TRANSACTION STATE, PROMPT PARSER & HISTORY PERSISTENCE HELPERS
# =========================================================================
PRESET_SCENARIOS = {
    "Verified Fraud #541 (€0.00 · 406s)": 541,
    "Verified Fraud #623 (€529.00 · 472s)": 623,
    "Verified Fraud #4920 (€239.93 · 4,462s)": 4920,
    "Verified Legitimate #0 (€149.62 · 0s)": 0,
    "Verified Legitimate #100 (€4.99 · 68s)": 100,
    "Verified Legitimate #1000 (€1.00 · 755s)": 1000,
}


def get_model_registry(exp_bundle: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {
        "balanced_lr": {
            "key": "balanced_lr",
            "label": "Balanced Logistic Regression",
            "short_tag": "class_weight='balanced'",
            "recall_note": "91.84% Held-Out Recall",
            "pipeline": exp_bundle["balanced_model"],
            "accent": "#C4B5FD",
        },
        "baseline_lr": {
            "key": "baseline_lr",
            "label": "Standard Logistic Regression",
            "short_tag": "Unweighted Baseline",
            "recall_note": "63.27% Held-Out Recall",
            "pipeline": exp_bundle["baseline_model"],
            "accent": "#93C5FD",
        },
    }


def populate_inputs_from_row(dataframe: pd.DataFrame, row_index: int) -> None:
    """Loads a specific dataset row into widget state without leaking Class."""
    row_series = dataframe[TRANSACTION_FEATURE_ORDER].iloc[row_index]
    for col in TRANSACTION_FEATURE_ORDER:
        val = float(row_series[col])
        if col == "Time":
            st.session_state[f"tx_field_{col}"] = f"{val:.0f}" if val.is_integer() else str(val)
        elif col == "Amount":
            st.session_state[f"tx_field_{col}"] = f"{val:.2f}"
        else:
            st.session_state[f"tx_field_{col}"] = str(val)
    st.session_state["tx_loaded_row_idx"] = int(row_index)
    st.session_state["tx_loaded_ground_truth"] = int(dataframe["Class"].iloc[row_index])


def populate_zero_inputs() -> None:
    """Resets all 30 transaction feature fields to zero."""
    for col in TRANSACTION_FEATURE_ORDER:
        st.session_state[f"tx_field_{col}"] = "0.00" if col == "Amount" else "0.0"
    st.session_state["tx_loaded_row_idx"] = None
    st.session_state["tx_loaded_ground_truth"] = None


def ensure_tx_session_defaults(dataframe: pd.DataFrame) -> None:
    """Initializes transaction analysis state safely."""
    if "tx_model_key" not in st.session_state or st.session_state["tx_model_key"] not in ("balanced_lr", "baseline_lr"):
        st.session_state["tx_model_key"] = "balanced_lr"
    if "tx_threshold" not in st.session_state:
        st.session_state["tx_threshold"] = 0.50
    if "tx_source_mode" not in st.session_state:
        st.session_state["tx_source_mode"] = "Preset Scenarios"
    if "tx_preset_choice" not in st.session_state:
        st.session_state["tx_preset_choice"] = list(PRESET_SCENARIOS.keys())[0]
    if "tx_custom_row_idx" not in st.session_state:
        st.session_state["tx_custom_row_idx"] = 541
    if "tx_field_Time" not in st.session_state:
        populate_inputs_from_row(dataframe, 541)
        st.session_state["tx_source_marker"] = ("preset", 541)
    if "tx_last_prompt" not in st.session_state:
        st.session_state["tx_last_prompt"] = "Analyze verified transaction #541"


def persist_current_tx_to_history(dataframe: pd.DataFrame, source_label_override: Optional[str] = None) -> Optional[str]:
    """
    Validates current transaction inputs, runs both models + local explanation,
    and persists a privacy-safe record to SQLite history.
    """
    raw_inputs = {col: st.session_state.get(f"tx_field_{col}", "") for col in TRANSACTION_FEATURE_ORDER}
    try:
        validated_df = validate_and_build_transaction_df(raw_inputs)
    except ValueError:
        return None

    exp_bundle = get_cached_experiment_results(dataframe)
    registry = get_model_registry(exp_bundle)
    model_key = st.session_state.get("tx_model_key", "balanced_lr")
    if model_key not in registry:
        model_key = "balanced_lr"
    alt_key = "baseline_lr" if model_key == "balanced_lr" else "balanced_lr"
    thr = float(st.session_state.get("tx_threshold", 0.50))

    primary_pred = predict_transaction(
        model_pipeline=registry[model_key]["pipeline"],
        transaction_input=validated_df,
        model_key=model_key,
        model_label=registry[model_key]["label"],
        threshold=thr,
    )
    alt_pred = predict_transaction(
        model_pipeline=registry[alt_key]["pipeline"],
        transaction_input=validated_df,
        model_key=alt_key,
        model_label=registry[alt_key]["label"],
        threshold=thr,
    )
    expl = explain_transaction_prediction(
        model_pipeline=registry[model_key]["pipeline"],
        transaction_input=validated_df,
        top_k=5,
    )

    loaded_idx = st.session_state.get("tx_loaded_row_idx")
    if source_label_override:
        src_lbl = source_label_override
    elif loaded_idx is not None:
        orig_row = dataframe[TRANSACTION_FEATURE_ORDER].iloc[loaded_idx].to_numpy(dtype=np.float64)
        curr_row = validated_df[TRANSACTION_FEATURE_ORDER].iloc[0].to_numpy(dtype=np.float64)
        src_lbl = f"Dataset Row #{loaded_idx:,}" if np.allclose(orig_row, curr_row, rtol=1e-9, atol=1e-9) else "Custom Input"
    else:
        src_lbl = "Custom Input"

    analysis_id = save_analysis_record(
        transaction_amount=float(validated_df["Amount"].iloc[0]),
        model_used=primary_pred["model_label"],
        model_key=model_key,
        predicted_class=primary_pred["predicted_class"],
        prediction_label=primary_pred["prediction_label"],
        fraud_probability=float(primary_pred["fraud_probability"] or 0.0),
        threshold=thr,
        source_label=src_lbl,
        alt_model_label=alt_pred["model_label"],
        alt_prediction_label=alt_pred["prediction_label"],
        alt_fraud_probability=float(alt_pred["fraud_probability"] or 0.0),
        top_factors=expl["top_contributors"],
    )
    st.session_state["tx_last_saved_id"] = analysis_id
    return analysis_id


def apply_transaction_prompt(prompt_text: str, dataframe: pd.DataFrame, record_history: bool = True) -> Tuple[bool, str]:
    """
    Parses a natural-language or key-value transaction query (e.g. 'row 623',
    'amount 5000', 'Time=406 Amount=120 V14=-8.5', 'standard model row 541')
    and updates session state deterministically.
    """
    text = (prompt_text or "").strip()
    if not text:
        return False, "Please enter a row index (e.g. `541`), scenario, or feature values like `Amount=500`."

    lowered = text.lower()
    st.session_state["tx_last_prompt"] = text

    if any(tok in lowered for tok in ("standard lr", "baseline", "unweighted", "standard model")):
        st.session_state["tx_model_key"] = "baseline_lr"
    elif any(tok in lowered for tok in ("balanced lr", "weighted", "balanced model", "cost-sensitive")):
        st.session_state["tx_model_key"] = "balanced_lr"

    feature_overrides: Dict[str, str] = {}
    for match in re.finditer(r"\b(time|amount|v(?:[1-9]|1\d|2[0-8]))\s*(?:=|:|\bis\b|\s)\s*[€$]?\s*(-?\d+(?:\.\d+)?)\b", lowered):
        raw_key, raw_num = match.group(1), match.group(2)
        canon_key = "Time" if raw_key == "time" else ("Amount" if raw_key == "amount" else raw_key.upper())
        feature_overrides[canon_key] = raw_num

    if "Amount" not in feature_overrides:
        curr_match = re.search(r"[€$]\s*(\d+(?:\.\d+)?)", text)
        if curr_match:
            feature_overrides["Amount"] = curr_match.group(1)

    row_match = re.search(r"(?:row|index|tx|transaction|#)\s*#?\s*(\d+)\b", lowered)
    if not row_match and re.fullmatch(r"\s*#?\s*(\d+)\s*", lowered):
        row_match = re.fullmatch(r"\s*#?\s*(\d+)\s*", lowered)

    if row_match:
        idx = int(row_match.group(1))
        if idx < 0 or idx >= len(dataframe):
            return False, f"Row index `{idx:,}` is out of range. Choose a row between `0` and `{len(dataframe) - 1:,}`."
        populate_inputs_from_row(dataframe, idx)
        st.session_state["tx_source_mode"] = "Dataset Row Index"
        st.session_state["tx_custom_row_idx"] = idx
        st.session_state["tx_source_marker"] = ("row", idx)
        if feature_overrides:
            for k, v in feature_overrides.items():
                st.session_state[f"tx_field_{k}"] = v
            st.session_state["tx_source_mode"] = "Custom Manual Entry"
            st.session_state["tx_source_marker"] = ("manual",)
            st.session_state["tx_loaded_row_idx"] = None
            st.session_state["tx_loaded_ground_truth"] = None
        if record_history:
            persist_current_tx_to_history(dataframe)
        return True, f"Loaded dataset row #{idx:,}."

    if feature_overrides:
        if any(tok in lowered for tok in ("zero", "blank", "empty", "new")):
            populate_zero_inputs()
        for k, v in feature_overrides.items():
            st.session_state[f"tx_field_{k}"] = v
        st.session_state["tx_source_mode"] = "Custom Manual Entry"
        st.session_state["tx_source_marker"] = ("manual",)
        st.session_state["tx_loaded_row_idx"] = None
        st.session_state["tx_loaded_ground_truth"] = None
        if record_history:
            persist_current_tx_to_history(dataframe)
        return True, "Applied custom feature values."

    if "fraud" in lowered:
        populate_inputs_from_row(dataframe, 541)
        st.session_state["tx_source_mode"] = "Preset Scenarios"
        st.session_state["tx_preset_choice"] = list(PRESET_SCENARIOS.keys())[0]
        st.session_state["tx_source_marker"] = ("preset", 541)
        if record_history:
            persist_current_tx_to_history(dataframe)
        return True, "Loaded verified fraud case #541."

    if any(tok in lowered for tok in ("legit", "legitimate", "normal", "safe")):
        populate_inputs_from_row(dataframe, 0)
        st.session_state["tx_source_mode"] = "Preset Scenarios"
        st.session_state["tx_preset_choice"] = list(PRESET_SCENARIOS.keys())[3]
        st.session_state["tx_source_marker"] = ("preset", 0)
        if record_history:
            persist_current_tx_to_history(dataframe)
        return True, "Loaded verified legitimate case #0."

    return (
        False,
        "Could not identify a row index or feature values in that request. Try `row 541`, `row 623`, or `Amount=5000 Time=406`.",
    )


# =========================================================================
# NAVIGATION CALLBACKS
# =========================================================================
def navigate_to(page_name: str) -> None:
    st.session_state.current_page = page_name


def select_row_and_navigate(row_idx: int, target_page: Optional[str] = None, save_history: bool = True) -> None:
    ensure_tx_session_defaults(df)
    populate_inputs_from_row(df, row_idx)
    st.session_state["tx_source_mode"] = "Dataset Row Index"
    st.session_state["tx_custom_row_idx"] = row_idx
    st.session_state["tx_source_marker"] = ("row", row_idx)
    st.session_state["tx_last_prompt"] = f"Analyze dataset row #{row_idx:,}"
    if save_history:
        persist_current_tx_to_history(df)
    if target_page is not None:
        st.session_state.current_page = target_page


def zero_tx_fields_cb() -> None:
    populate_zero_inputs()
    st.session_state["tx_source_mode"] = "Custom Manual Entry"
    st.session_state["tx_source_marker"] = ("manual",)
    st.session_state["tx_last_prompt"] = "Analyze zero-initialized transaction vector"


def load_template_cb(row_idx: int) -> None:
    populate_inputs_from_row(df, row_idx)
    st.session_state["tx_loaded_row_idx"] = None
    st.session_state["tx_loaded_ground_truth"] = None


# =========================================================================
# REFINED SAAS MATPLOTLIB CHARTS
# =========================================================================
def render_class_distribution_chart(summary_data: Dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 3.5), facecolor="#111114")
    ax.set_facecolor("#111114")

    labels = ["Legitimate (Class 0)", "Fraudulent (Class 1)"]
    counts = [summary_data["legit_count"], summary_data["fraud_count"]]
    colors = ["#60A5FA", "#F87171"]

    bars = ax.bar(labels, counts, color=colors, width=0.42, alpha=0.9, edgecolor="none")
    ax.set_yscale("log")
    ax.set_ylim(100, max(counts) * 3.2)
    ax.set_ylabel("Transaction Count (Log₁₀)", fontsize=9.5, color="#A1A1AA")
    ax.set_title("Class Distribution (Log Scale)", fontsize=11, fontweight="bold", color="#F5F5F5", pad=12)

    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#27272A")
    ax.set_axisbelow(True)
    ax.tick_params(colors="#A1A1AA", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#27272A")
    ax.spines["bottom"].set_color("#27272A")

    for bar, count, pct in zip(bars, counts, [summary_data["legit_percentage"], summary_data["fraud_percentage"]]):
        height = bar.get_height()
        ax.annotate(
            f"{count:,}\n({pct:.3f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="semibold",
            color="#F5F5F5",
        )

    plt.tight_layout(pad=1.2)
    return fig


def render_amount_distribution_chart(df_data: pd.DataFrame) -> plt.Figure:
    amounts_legit = df_data[df_data["Class"] == 0]["Amount"]
    amounts_fraud = df_data[df_data["Class"] == 1]["Amount"]
    log_legit = np.log10(amounts_legit + 1)
    log_fraud = np.log10(amounts_fraud + 1)

    fig, (ax_hist, ax_box) = plt.subplots(
        2, 1, figsize=(7.2, 4.7), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]}, facecolor="#111114"
    )
    ax_hist.set_facecolor("#111114")
    ax_box.set_facecolor("#111114")

    max_val = max(log_legit.max(), log_fraud.max())
    bins = np.linspace(0, max_val, 36)

    ax_hist.hist(
        log_legit,
        bins=bins,
        density=True,
        alpha=0.55,
        color="#60A5FA",
        label=f"Legitimate (Median: €{amounts_legit.median():.2f})",
        edgecolor="#111114",
        linewidth=0.6,
    )
    ax_hist.hist(
        log_fraud,
        bins=bins,
        density=True,
        alpha=0.65,
        color="#F87171",
        label=f"Fraudulent (Median: €{amounts_fraud.median():.2f})",
        edgecolor="#111114",
        linewidth=0.6,
    )

    ax_hist.set_ylabel("Density", fontsize=9.5, color="#A1A1AA")
    ax_hist.set_title("Log-Transformed Amount Distribution", fontsize=11, fontweight="bold", color="#F5F5F5", pad=10)
    ax_hist.tick_params(colors="#A1A1AA", labelsize=8.8)
    ax_hist.grid(True, linestyle="--", alpha=0.45, color="#27272A")
    ax_hist.set_axisbelow(True)

    leg = ax_hist.legend(loc="upper right", facecolor="#19191E", edgecolor="#27272A", fontsize=8.5)
    for t in leg.get_texts():
        t.set_color("#F5F5F5")

    box_plot = ax_box.boxplot(
        [log_legit, log_fraud],
        vert=False,
        patch_artist=True,
        tick_labels=["Legit", "Fraud"],
        widths=0.52,
        medianprops=dict(color="#F5F5F5", linewidth=1.6),
        whiskerprops=dict(color="#71717A", linewidth=1.0),
        capprops=dict(color="#71717A", linewidth=1.0),
        flierprops=dict(marker="o", markersize=2.5, markerfacecolor="#71717A", markeredgecolor="none", alpha=0.45),
    )
    box_plot["boxes"][0].set_facecolor("#60A5FA")
    box_plot["boxes"][1].set_facecolor("#F87171")
    for b in box_plot["boxes"]:
        b.set_alpha(0.65)
        b.set_edgecolor("#27272A")

    tick_vals = [0, 1, 2, 3, 4]
    tick_labels = ["€0\n(10⁰)", "€9\n(10¹)", "€99\n(10²)", "€999\n(10³)", "€9,999+\n(10⁴)"]
    ax_box.set_xticks(tick_vals)
    ax_box.set_xticklabels(tick_labels, fontsize=8.5, color="#A1A1AA")
    ax_box.set_xlabel("Transaction Amount (Log₁₀ Scale in EUR)", fontsize=9.5, color="#A1A1AA")
    ax_box.tick_params(colors="#A1A1AA", labelsize=8.5)
    ax_box.grid(True, linestyle="--", alpha=0.45, color="#27272A")
    ax_box.set_axisbelow(True)

    for ax in (ax_hist, ax_box):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#27272A")
        ax.spines["bottom"].set_color("#27272A")

    plt.tight_layout(pad=1.2)
    return fig


def render_live_history_trend_chart(trend_records: List[Dict[str, Any]]) -> plt.Figure:
    """Renders cumulative fraud detection rate & per-analysis risk score across live sessions."""
    fig, ax = plt.subplots(figsize=(8.8, 3.2), facecolor="#111114")
    ax.set_facecolor("#111114")

    indices = np.arange(1, len(trend_records) + 1)
    probs = [float(r["fraud_probability"]) * 100.0 for r in trend_records]
    preds = [int(r["predicted_class"]) for r in trend_records]
    cum_fraud_rate = np.cumsum(preds) / indices * 100.0

    ax.plot(indices, probs, color="#A5B4FC", linewidth=1.8, marker="o", markersize=4.5, label="Predicted Fraud Probability (%)")
    ax.plot(indices, cum_fraud_rate, color="#67E8F9", linewidth=1.8, linestyle="--", label="Cumulative Flagged Rate (%)")

    fraud_idx = [i for i, p in zip(indices, preds) if p == 1]
    fraud_probs = [pr for pr, p in zip(probs, preds) if p == 1]
    if fraud_idx:
        ax.scatter(fraud_idx, fraud_probs, color="#F87171", s=42, zorder=5, label="Classified Fraud")

    ax.set_title("Live Application Analysis Trend", fontsize=10.8, fontweight="bold", color="#F5F5F5", pad=10)
    ax.set_xlabel("Analysis Sequence #", fontsize=9, color="#A1A1AA")
    ax.set_ylabel("Percentage (%)", fontsize=9, color="#A1A1AA")
    ax.set_ylim(-4, 108)
    ax.grid(True, linestyle="--", alpha=0.45, color="#27272A")
    ax.set_axisbelow(True)
    ax.tick_params(colors="#A1A1AA", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#27272A")
    ax.spines["bottom"].set_color("#27272A")

    leg = ax.legend(loc="upper right", frameon=True, facecolor="#19191E", edgecolor="#27272A", fontsize=8)
    for t in leg.get_texts():
        t.set_color("#F5F5F5")

    plt.tight_layout(pad=1.2)
    return fig


# =========================================================================
# TOP NAVIGATION BAR
# =========================================================================
NAV_ITEMS = [
    ("Overview", "nav_btn_overview"),
    ("Dataset Explorer", "nav_btn_explorer"),
    ("Model Comparison", "nav_btn_model"),
    ("Test a Transaction", "nav_btn_test"),
    ("Batch Scanner", "nav_btn_batch"),
    ("Help", "nav_btn_help"),
]

with st.container(key="top_navbar"):
    nav_cols = st.columns([1.95, 0.85, 1.25, 1.32, 1.38, 1.12, 0.65])
    with nav_cols[0]:
        brand_icon = get_icon("shield-check", 16, "#A5B4FC")
        render_html(
            f"""
            <div class="brand-lockup">
                <div class="brand-mark">{brand_icon}</div>
                <span class="brand-name">FraudLens</span>
                <span class="brand-badge">ML Risk Studio</span>
            </div>
            """
        )
    for col_widget, (page_name, btn_key) in zip(nav_cols[1:], NAV_ITEMS):
        with col_widget:
            is_active = st.session_state.current_page == page_name
            st.button(
                page_name,
                key=btn_key,
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=navigate_to,
                args=(page_name,),
            )

render_html('<div class="nav-wrapper"></div>')


# =========================================================================
# PAGE 1: OVERVIEW
# =========================================================================
if st.session_state.current_page == "Overview":
    exp_bundle = get_cached_experiment_results(df)
    res_base = exp_bundle["results_baseline"]
    res_bal = exp_bundle["results_balanced"]
    actual_frauds_test = int(exp_bundle["y_test"].sum())
    test_count = len(exp_bundle["y_test"])
    recall_lift = (res_bal["recall"] - res_base["recall"]) * 100
    history_summary = get_history_summary(recent_limit=5)

    # 1. Centered Hero Section
    render_html(
        """
        <div class="hero-wrap">
            <div class="hero-eyebrow">IMBALANCE-AWARE CREDIT CARD FRAUD INTELLIGENCE</div>
            <h1 class="hero-title">
                Detect fraud with<br>
                <span class="hero-gradient-word">clarity</span> and precision.
            </h1>
            <p class="hero-subtitle">
                Interactive fraud investigation platform powered by dual Logistic Regression pipelines, threshold simulation, batch CSV scanning, and coefficient-level explainability.
            </p>
        </div>
        """
    )

    # 2. Prominent Transaction Analysis Bar + Secondary Actions
    _, hero_center_col, _ = st.columns([0.75, 3.5, 0.75])
    with hero_center_col:
        with st.form("overview_quick_analyze_form", border=False):
            q_col1, q_col2 = st.columns([3.3, 1.4])
            with q_col1:
                overview_query = st.text_input(
                    "Quick Transaction Analysis",
                    placeholder="Enter row index (e.g. 541, 623, 0) or Amount=5000...",
                    label_visibility="collapsed",
                )
            with q_col2:
                analyze_submitted = st.form_submit_button("Analyze Transaction", width="stretch")

        if analyze_submitted:
            ensure_tx_session_defaults(df)
            query_to_run = overview_query.strip() if overview_query and overview_query.strip() else "row 541"
            apply_transaction_prompt(query_to_run, df, record_history=True)
            st.session_state.current_page = "Test a Transaction"
            st.rerun()

        st.markdown('<div class="pill-row">', unsafe_allow_html=True)
        p_cols = st.columns([1.1, 1.1, 1.15, 1.25])
        quick_pills = [
            ("Fraud #541 (€0.00)", "pill_fraud_541", 541),
            ("Fraud #623 (€529.00)", "pill_fraud_623", 623),
            ("Legitimate #0 (€149.62)", "pill_legit_0", 0),
        ]
        for p_col, (p_label, p_key, p_row) in zip(p_cols[:3], quick_pills):
            with p_col:
                st.button(
                    p_label,
                    key=p_key,
                    type="secondary",
                    width="stretch",
                    on_click=select_row_and_navigate,
                    args=(p_row, "Test a Transaction", True),
                )
        with p_cols[3]:
            st.button(
                "Compare Models →",
                key="cta_overview_models",
                type="secondary",
                width="stretch",
                on_click=navigate_to,
                args=("Model Comparison",),
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div style="height: 1.4rem;"></div>', unsafe_allow_html=True)

    # 3. SECTION A: Live Application Analysis Activity (Strictly separated from dataset/test metrics)
    render_html(
        """
        <div class="section-heading">Live Application Analysis Activity</div>
        <div class="section-caption">Real-time metrics persisted from transactions analyzed in this FraudLens workspace (SQLite).</div>
        """
    )
    l1, l2, l3, l4 = st.columns(4)
    live_cards = [
        ("Transactions Analyzed", f"{history_summary['total_analyzed']:,}", "Persisted single-tx runs", "activity", "#A5B4FC"),
        ("Flagged Potentially Fraudulent", f"{history_summary['fraud_count']:,}", f"{history_summary['fraud_rate_pct']:.1f}% of live analyses", "shield-alert", "#F87171"),
        ("Classified Legitimate", f"{history_summary['legit_count']:,}", "Cleared below threshold", "shield-check", "#4ADE80"),
        ("Mean Fraud Score", f"{history_summary['avg_fraud_prob'] * 100:.1f}%" if history_summary["total_analyzed"] > 0 else "—", "Across analyzed runs", "trending-up", "#67E8F9"),
    ]
    for col_l, (lbl, val, sub, ico_name, ico_color) in zip((l1, l2, l3, l4), live_cards):
        with col_l:
            ico = get_icon(ico_name, 15, ico_color)
            render_html(
                f"""
                <div class="saas-card">
                    <div class="metric-label"><span>{lbl}</span>{ico}</div>
                    <div class="metric-value mono" style="font-size: 1.6rem;">{val}</div>
                    <div class="metric-sub">{sub}</div>
                </div>
                """
            )

    st.markdown('<div style="height: 0.9rem;"></div>', unsafe_allow_html=True)

    col_recent, col_trend = st.columns([1.05, 1.0], gap="large")
    with col_recent:
        st.markdown('<div class="section-heading" style="font-size:1rem;">Recent Analyses</div>', unsafe_allow_html=True)
        if history_summary["recent_records"]:
            recent_df = pd.DataFrame(
                [
                    {
                        "ID": r["analysis_id"],
                        "Source": r["source_label"],
                        "Amount": f"€{r['transaction_amount']:,.2f}",
                        "Model": "Balanced LR" if r["model_key"] == "balanced_lr" else "Standard LR",
                        "Prediction": r["prediction_label"],
                        "Prob": f"{r['fraud_probability'] * 100:.1f}%",
                        "Thr": f"{r['threshold']:.2f}",
                    }
                    for r in history_summary["recent_records"]
                ]
            )
            st.dataframe(recent_df, width="stretch", hide_index=True, height=220)
        else:
            render_html(
                """
                <div class="callout-box info">
                    <div class="callout-title" style="color: #93C5FD;">No Live Analyses Recorded Yet</div>
                    <div class="callout-body">
                        Analyze a transaction using the search bar above or in <strong>Test a Transaction</strong> to populate live history and detection trends.
                    </div>
                </div>
                """
            )

    with col_trend:
        st.markdown('<div class="section-heading" style="font-size:1rem;">Live Fraud Detection Trend</div>', unsafe_allow_html=True)
        if len(history_summary["trend_records"]) >= 2:
            fig_trend = render_live_history_trend_chart(history_summary["trend_records"])
            st.pyplot(fig_trend)
            plt.close(fig_trend)
        else:
            render_html(
                """
                <div class="callout-box" style="min-height: 150px;">
                    <div class="callout-title" style="color: #A1A1AA;">Insufficient Historical Samples for Trend</div>
                    <div class="callout-body">
                        At least <strong>2 analyzed transactions</strong> are required to plot live fraud probability and cumulative detection rate trends.
                        Run another inspection in <strong>Test a Transaction</strong> to activate the live trend chart.
                    </div>
                </div>
                """
            )

    st.markdown("---")

    # 4. SECTION B: Held-Out Test-Set Evaluation Results (Benchmark Card)
    render_html(
        f"""
        <div class="saas-card-elevated">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 1.05rem;">
                <span style="font-size: 0.82rem; font-weight: 600; color: #C4B5FD;">HELD-OUT TEST-SET EVALUATION (STATIC BENCHMARK)</span>
                <span class="mono" style="font-size: 0.78rem; color: #71717A;">N = {test_count:,} · {actual_frauds_test} Actual Frauds · Threshold = 0.50</span>
            </div>
            <div style="display: flex; align-items: baseline; flex-wrap: wrap; gap: 18px; margin-bottom: 1.3rem;">
                <div>
                    <div class="mono" style="font-size: 2.6rem; font-weight: 700; letter-spacing: -0.04em; color: #F5F5F5; line-height: 1;">
                        {res_bal['recall'] * 100:.1f}%
                    </div>
                    <div style="font-size: 0.84rem; color: #C4B5FD; font-weight: 500; margin-top: 4px;">
                        Balanced LR Fraud Recall (+{recall_lift:.1f}% vs. Standard LR)
                    </div>
                </div>
                <div style="font-size: 0.88rem; color: #A1A1AA; max-width: 470px; line-height: 1.55;">
                    On identical unseen test data, cost-sensitive weighting (<code style="color:#E4E4E7;">class_weight='balanced'</code>) catches
                    <strong style="color:#F5F5F5;">{res_bal['tp']} of {actual_frauds_test}</strong> fraud attempts, cutting missed frauds from
                    <strong style="color:#F87171;">{res_base['fn']}</strong> down to <strong style="color:#4ADE80;">{res_bal['fn']}</strong>.
                </div>
            </div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px;">
                <div class="saas-card-inner tinted-lavender">
                    <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px;">
                        <span style="font-size: 0.86rem; font-weight: 600; color: #F5F5F5;">Balanced Logistic Regression</span>
                        <span class="mono" style="font-size: 1.05rem; font-weight: 700; color: #C4B5FD;">{res_bal['recall'] * 100:.2f}%</span>
                    </div>
                    <div style="font-size: 0.78rem; color: #A1A1AA;">
                        ROC-AUC {res_bal['roc_auc']:.4f} · PR-AUC {res_bal['pr_auc']:.4f} · Precision {res_bal['precision'] * 100:.2f}%
                    </div>
                    <div class="progress-track">
                        <div class="progress-fill-lavender" style="width: {res_bal['recall'] * 100:.1f}%;"></div>
                    </div>
                </div>
                <div class="saas-card-inner tinted-blue">
                    <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px;">
                        <span style="font-size: 0.86rem; font-weight: 600; color: #F5F5F5;">Standard Logistic Regression</span>
                        <span class="mono" style="font-size: 1.05rem; font-weight: 700; color: #93C5FD;">{res_base['recall'] * 100:.2f}%</span>
                    </div>
                    <div style="font-size: 0.78rem; color: #A1A1AA;">
                        ROC-AUC {res_base['roc_auc']:.4f} · PR-AUC {res_base['pr_auc']:.4f} · Precision {res_base['precision'] * 100:.2f}%
                    </div>
                    <div class="progress-track">
                        <div class="progress-fill-blue" style="width: {res_base['recall'] * 100:.1f}%;"></div>
                    </div>
                </div>
            </div>
        </div>
        """
    )

    st.markdown('<div style="height: 1.4rem;"></div>', unsafe_allow_html=True)

    # 5. SECTION C: Reference Dataset Statistics (Clearly labeled)
    render_html(
        """
        <div class="section-heading">Reference Dataset Statistics</div>
        <div class="section-caption">Full European Cardholders dataset (2013) prior to 80/20 stratified train/test partitioning.</div>
        """
    )
    c1, c2, c3, c4 = st.columns(4)
    stat_cards = [
        ("Total Dataset Rows", f"{summary['total_rows']:,}", "European cardholders (48h)", "database", "#93C5FD"),
        ("Legitimate Records", f"{summary['legit_count']:,}", f"{summary['legit_percentage']:.2f}% of dataset", "shield-check", "#4ADE80"),
        ("Fraudulent Records", f"{summary['fraud_count']:,}", f"{summary['fraud_percentage']:.4f}% prevalence", "shield-alert", "#F87171"),
        ("Imbalance Ratio", summary["imbalance_ratio"], "1 fraud per ~578 legitimate", "scale", "#C4B5FD"),
    ]
    for col_card, (lbl, val, sub, ico_name, ico_color) in zip((c1, c2, c3, c4), stat_cards):
        with col_card:
            ico = get_icon(ico_name, 15, ico_color)
            render_html(
                f"""
                <div class="saas-card">
                    <div class="metric-label"><span>{lbl}</span>{ico}</div>
                    <div class="metric-value mono" style="font-size: 1.55rem;">{val}</div>
                    <div class="metric-sub">{sub}</div>
                </div>
                """
            )

    st.markdown("---")

    # 6. Class Imbalance & Accuracy Paradox Explanation
    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        ico_prob = get_icon("crosshair", 17, "#A5B4FC")
        render_html(
            f"""
            <div class="saas-card">
                <div class="section-heading" style="margin-bottom: 0.6rem;">
                    {ico_prob}<span>The Extreme Class Imbalance Problem</span>
                </div>
                <p style="font-size: 0.89rem; color: #A1A1AA; line-height: 1.65; margin-bottom: 0.85rem;">
                    Only <strong style="color:#F5F5F5;">17 out of every 10,000</strong> transactions are fraudulent. Unweighted classifiers optimize overall error rate, pulling the decision boundary away from rare fraud cases.
                </p>
                <div class="callout-box info" style="margin-bottom: 0;">
                    <div class="callout-title" style="color: #93C5FD;">Cost-Sensitive Solution</div>
                    <div class="callout-body">
                        <code>class_weight='balanced'</code> penalizes missed fraud roughly <strong>577× more heavily</strong> during L-BFGS optimization, recovering minority recall without resampling the test set.
                    </div>
                </div>
            </div>
            """
        )

    with col_right:
        ico_warn = get_icon("triangle-alert", 17, "#F87171")
        render_html(
            f"""
            <div class="saas-card">
                <div class="section-heading" style="margin-bottom: 0.6rem;">
                    {ico_warn}<span>Why Accuracy Fails: The Accuracy Paradox</span>
                </div>
                <p style="font-size: 0.89rem; color: #A1A1AA; line-height: 1.65; margin-bottom: 0.85rem;">
                    A naive model predicting <strong style="color:#F5F5F5;">Legitimate (Class 0)</strong> for every transaction achieves <strong style="color:#F5F5F5;">99.83% accuracy</strong> while missing <strong style="color:#F87171;">100% of frauds</strong>.
                </p>
                <div class="callout-box fraud" style="margin-bottom: 0;">
                    <div class="callout-title" style="color: #F87171;">Evaluation Discipline</div>
                    <div class="callout-body">
                        FraudLens relies on <strong>Recall</strong>, <strong>PR-AUC</strong>, <strong>ROC-AUC</strong>, and interactive threshold trade-off simulation on unmodified test data.
                    </div>
                </div>
            </div>
            """
        )


# =========================================================================
# PAGE 2: DATASET EXPLORER
# =========================================================================
elif st.session_state.current_page == "Dataset Explorer":
    render_html(
        """
        <div class="page-header">
            <div class="page-eyebrow">DATASET INTELLIGENCE</div>
            <h1 class="page-title">Dataset Explorer</h1>
            <p class="page-subtitle">
                Inspecting the European cardholder benchmark (284,807 transactions across 30 numerical features and binary fraud labels).
            </p>
        </div>
        """
    )

    d1, d2, d3, d4 = st.columns(4)
    explorer_cards = [
        ("Total Records", f"{summary['total_rows']:,}", "48-hour continuous window", "database", "#93C5FD"),
        ("Input Features", f"{summary['total_columns'] - 1}", "+1 binary target (Class)", "layers", "#C4B5FD"),
        ("Missing Values", f"{summary['missing_values']:,}", "100% schema completeness", "circle-check", "#4ADE80"),
        ("Duplicate Rows", f"{summary['duplicate_rows']:,}", "Retained to preserve dynamics", "activity", "#A1A1AA"),
    ]
    for col_k, (lbl, val, sub, ico_name, ico_color) in zip((d1, d2, d3, d4), explorer_cards):
        with col_k:
            ico = get_icon(ico_name, 15, ico_color)
            render_html(
                f"""
                <div class="saas-card">
                    <div class="metric-label"><span>{lbl}</span>{ico}</div>
                    <div class="metric-value mono" style="font-size: 1.6rem;">{val}</div>
                    <div class="metric-sub">{sub}</div>
                </div>
                """
            )

    st.markdown("---")

    col_dist, col_feat = st.columns([1.05, 1.0], gap="large")
    with col_dist:
        render_html(
            """
            <div class="section-heading">Class Distribution</div>
            <div class="section-caption">Extreme rarity of fraudulent activity (0.1727%) visualized on a log₁₀ scale.</div>
            """
        )
        fig_class = render_class_distribution_chart(summary)
        st.pyplot(fig_class)
        plt.close(fig_class)

    with col_feat:
        ico_lock = get_icon("lock", 16, "#A5B4FC")
        render_html(
            f"""
            <div class="saas-card">
                <div class="section-heading" style="margin-bottom: 0.6rem;">
                    {ico_lock}<span>Feature Architecture & Privacy</span>
                </div>
                <p style="font-size: 0.88rem; color: #A1A1AA; line-height: 1.6; margin-bottom: 0.9rem;">
                    To protect cardholder confidentiality under PCI-DSS, original attributes were anonymized via
                    <strong style="color:#F5F5F5;">Principal Component Analysis (PCA)</strong>, leaving only
                    <code style="color:#E4E4E7;">Time</code> and <code style="color:#E4E4E7;">Amount</code> in original units.
                </p>
                <div style="display: grid; gap: 8px; font-size: 0.85rem;">
                    <div class="saas-card-inner" style="padding: 0.72rem 0.95rem;">
                        <strong style="color:#F5F5F5;">Time</strong>
                        <span style="color:#A1A1AA;"> — Elapsed seconds since the first transaction in the 48-hour log.</span>
                    </div>
                    <div class="saas-card-inner" style="padding: 0.72rem 0.95rem;">
                        <strong style="color:#F5F5F5;">V1 – V28</strong>
                        <span style="color:#A1A1AA;"> — 28 orthogonal PCA components capturing anonymized behavioral patterns.</span>
                    </div>
                    <div class="saas-card-inner" style="padding: 0.72rem 0.95rem;">
                        <strong style="color:#F5F5F5;">Amount</strong>
                        <span style="color:#A1A1AA;"> — Transaction monetary value in Euros (€).</span>
                    </div>
                    <div class="saas-card-inner" style="padding: 0.72rem 0.95rem;">
                        <strong style="color:#F5F5F5;">Class</strong>
                        <span style="color:#A1A1AA;"> — Ground-truth binary label (<code style="color:#4ADE80;">0</code> Legitimate, <code style="color:#F87171;">1</code> Fraudulent).</span>
                    </div>
                </div>
            </div>
            """
        )

    st.markdown("---")

    render_html(
        """
        <div class="section-heading">Fraud vs. Legitimate Transaction Amounts</div>
        <div class="section-caption">
            Log₁₀(Amount + 1) reveals structural differences between everyday spend and fraud patterns.
        </div>
        """
    )

    col_amt_chart, col_amt_stats = st.columns([1.35, 1.0], gap="large")
    with col_amt_chart:
        fig_amt = render_amount_distribution_chart(df)
        st.pyplot(fig_amt)
        plt.close(fig_amt)

    with col_amt_stats:
        amounts_legit = df[df["Class"] == 0]["Amount"]
        amounts_fraud = df[df["Class"] == 1]["Amount"]
        stats_table = pd.DataFrame(
            {
                "Statistic": ["Count", "Minimum", "25th Pct", "Median", "Mean", "75th Pct", "Maximum"],
                "Legitimate (€)": [
                    f"{len(amounts_legit):,}",
                    f"€{amounts_legit.min():.2f}",
                    f"€{amounts_legit.quantile(0.25):.2f}",
                    f"€{amounts_legit.median():.2f}",
                    f"€{amounts_legit.mean():.2f}",
                    f"€{amounts_legit.quantile(0.75):.2f}",
                    f"€{amounts_legit.max():,.2f}",
                ],
                "Fraudulent (€)": [
                    f"{len(amounts_fraud):,}",
                    f"€{amounts_fraud.min():.2f}",
                    f"€{amounts_fraud.quantile(0.25):.2f}",
                    f"€{amounts_fraud.median():.2f}",
                    f"€{amounts_fraud.mean():.2f}",
                    f"€{amounts_fraud.quantile(0.75):.2f}",
                    f"€{amounts_fraud.max():,.2f}",
                ],
            }
        )
        st.dataframe(stats_table, width="stretch", hide_index=True)

        ico_info = get_icon("circle-info", 15, "#93C5FD")
        render_html(
            f"""
            <div class="callout-box info" style="margin-top: 0.8rem;">
                <div class="callout-title" style="color: #93C5FD;">{ico_info} Micro-Charge Probing Pattern</div>
                <div class="callout-body">
                    The median fraudulent transaction (<strong>€{amounts_fraud.median():.2f}</strong>) is lower than the median legitimate transaction (<strong>€{amounts_legit.median():.2f}</strong>), reflecting small card-testing charges before larger transfers.
                </div>
            </div>
            """
        )

    st.markdown("---")

    render_html(
        """
        <div class="section-heading">Transaction Record Preview</div>
        <div class="section-caption">Filter records by ground-truth class to inspect PCA components and raw amounts.</div>
        """
    )

    opt_c1, opt_c2 = st.columns([1, 3])
    with opt_c1:
        preview_rows = st.selectbox("Rows to display", [10, 25, 50, 100], index=1)
    with opt_c2:
        filter_mode = st.radio(
            "Filter by class",
            ["All Transactions", "Only Legitimate (Class 0)", "Only Fraudulent (Class 1)"],
            horizontal=True,
        )

    if filter_mode == "Only Legitimate (Class 0)":
        preview_df = df[df["Class"] == 0].head(preview_rows)
    elif filter_mode == "Only Fraudulent (Class 1)":
        preview_df = df[df["Class"] == 1].head(preview_rows)
    else:
        preview_df = df.head(preview_rows)

    st.dataframe(preview_df, width="stretch", height=290)
    st.caption(f"Showing top {len(preview_df)} records for filter: {filter_mode}.")


# =========================================================================
# PAGE 3: MODEL COMPARISON & THRESHOLD SIMULATOR
# =========================================================================
elif st.session_state.current_page == "Model Comparison":
    render_html(
        """
        <div class="page-header">
            <div class="page-eyebrow">EMPIRICAL BENCHMARK & THRESHOLD OPTIMIZATION</div>
            <h1 class="page-title">Model Comparison</h1>
            <p class="page-subtitle">
                Evaluate unweighted Standard Logistic Regression against cost-sensitive Balanced Logistic Regression, and simulate custom decision thresholds on held-out test probabilities.
            </p>
        </div>
        """
    )

    try:
        with st.spinner("Loading held-out model evaluation results..."):
            exp_bundle = get_cached_experiment_results(df)
        res_base = exp_bundle["results_baseline"]
        res_bal = exp_bundle["results_balanced"]
        comp_df = exp_bundle["comparison_df"]
        y_test = exp_bundle["y_test"]
        test_size = len(y_test)
        actual_frauds = int(y_test.sum())
    except Exception as exp_err:
        ico_err = get_icon("circle-x", 18, "#F87171")
        render_html(
            f"""
            <div class="callout-box fraud">
                <div class="callout-title" style="color: #F87171;">{ico_err} Model Evaluation Failed</div>
                <div class="callout-body">{exp_err}</div>
            </div>
            """
        )
        st.stop()

    tab_bench, tab_sim = st.tabs(["Benchmark Overview (Threshold 0.50)", "Fraud Threshold Simulator"])

    with tab_bench:
        recall_diff = (res_bal["recall"] - res_base["recall"]) * 100
        fewer_misses = res_base["fn"] - res_bal["fn"]
        fn_reduction_pct = (fewer_misses / max(1, res_base["fn"])) * 100

        m1, m2, m3, m4, m5 = st.columns(5)
        metric_cards = [
            ("Recall (Balanced)", f"{res_bal['recall'] * 100:.2f}%", f"+{recall_diff:.2f}% vs. {res_base['recall'] * 100:.2f}%", "#C4B5FD"),
            ("Missed Frauds (FN)", f"{res_bal['fn']} / {actual_frauds}", f"-{fewer_misses} (-{fn_reduction_pct:.1f}% vs. {res_base['fn']})", "#4ADE80"),
            ("Precision (Balanced)", f"{res_bal['precision'] * 100:.2f}%", f"Baseline: {res_base['precision'] * 100:.2f}%", "#93C5FD"),
            ("PR-AUC", f"{res_bal['pr_auc']:.4f}", f"Baseline: {res_base['pr_auc']:.4f}", "#67E8F9"),
            ("ROC-AUC", f"{res_bal['roc_auc']:.4f}", f"Baseline: {res_base['roc_auc']:.4f}", "#A5B4FC"),
        ]
        for col_m, (lbl, val, sub, clr) in zip((m1, m2, m3, m4, m5), metric_cards):
            with col_m:
                render_html(
                    f"""
                    <div class="saas-card">
                        <div class="metric-label"><span>{lbl}</span></div>
                        <div class="metric-value mono" style="font-size: 1.48rem; color: {clr};">{val}</div>
                        <div class="metric-sub">{sub}</div>
                    </div>
                    """
                )

        st.markdown('<div style="height: 1.15rem;"></div>', unsafe_allow_html=True)

        render_html(
            f"""
            <div class="section-heading">Held-Out Test Metrics Summary</div>
            <div class="section-caption">Evaluated strictly on N = {test_size:,} unseen transactions ({actual_frauds} verified fraud cases, <code>random_state=42</code>).</div>
            """
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)

        st.markdown("---")

        col_cm, col_bar = st.columns([1.05, 1.0], gap="large")
        with col_cm:
            render_html(
                """
                <div class="section-heading">Confusion Matrices</div>
                <div class="section-caption">False Negatives (bottom-left) vs. False Positives (top-right).</div>
                """
            )
            fig_cm = plot_confusion_matrices(res_base, res_bal, dark_theme=True)
            st.pyplot(fig_cm)
            plt.close(fig_cm)

        with col_bar:
            render_html(
                """
                <div class="section-heading">Core Metric Comparison</div>
                <div class="section-caption">Precision, Recall, F1-Score, PR-AUC, and ROC-AUC side-by-side.</div>
                """
            )
            fig_bar = plot_metrics_comparison_bar_chart(res_base, res_bal, dark_theme=True)
            st.pyplot(fig_bar)
            plt.close(fig_bar)

        st.markdown("---")

        render_html(
            """
            <div class="section-heading">Precision–Recall & ROC Curves</div>
            <div class="section-caption">
                PR-AUC directly captures false-alarm trade-offs under 0.17% prevalence, whereas ROC-AUC measures global ranking separation.
            </div>
            """
        )
        fig_curves = plot_pr_and_roc_curves(res_base, res_bal, y_test, dark_theme=True)
        st.pyplot(fig_curves)
        plt.close(fig_curves)

        st.markdown("---")

        col_math, col_econ = st.columns(2, gap="large")
        with col_math:
            ico_brain = get_icon("brain-circuit", 17, "#C4B5FD")
            render_html(
                f"""
                <div class="saas-card">
                    <div class="section-heading" style="margin-bottom: 0.6rem;">
                        {ico_brain}<span>Why Class Weighting Shifts the Boundary</span>
                    </div>
                    <p style="font-size: 0.88rem; color: #A1A1AA; line-height: 1.65; margin-bottom: 0;">
                        In standard Logistic Regression, all samples carry equal weight (1.0). With <code>class_weight='balanced'</code>, scikit-learn assigns inverse class weights (<strong style="color:#F5F5F5;">w₀ ≈ 0.50</strong> vs. <strong style="color:#C4B5FD;">w₁ ≈ 289.14</strong>), penalizing missed fraud ~577× more heavily during training.
                    </p>
                </div>
                """
            )

        with col_econ:
            ico_scale = get_icon("scale", 17, "#93C5FD")
            render_html(
                f"""
                <div class="saas-card">
                    <div class="section-heading" style="margin-bottom: 0.6rem;">
                        {ico_scale}<span>Precision–Recall Business Trade-Off</span>
                    </div>
                    <p style="font-size: 0.88rem; color: #A1A1AA; line-height: 1.65; margin-bottom: 0;">
                        Balanced LR catches {res_bal['tp']} of {actual_frauds} frauds ({res_bal['recall']*100:.2f}% Recall) while producing {res_bal['fp']:,} false alarms ({res_bal['precision']*100:.2f}% Precision). In banking, false alarms trigger low-cost 2FA checks, whereas missed frauds cause direct chargeback loss.
                    </p>
                </div>
                """
            )

    # PHASE 3: INTERACTIVE FRAUD THRESHOLD SIMULATOR
    with tab_sim:
        render_html(
            """
            <div class="section-heading">Interactive Classification Threshold Simulator</div>
            <div class="section-caption">
                Adjust the decision cutoff applied to precomputed held-out test probabilities (N = 56,962) without retraining either model.
            </div>
            """
        )

        sim_threshold = st.slider(
            "Classification Probability Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.01,
            key="sim_threshold",
            help="Transactions with predicted fraud probability >= threshold are classified as Fraud (Class 1).",
        )

        sim_base = evaluate_at_threshold(y_test, res_base["y_proba"], sim_threshold)
        sim_bal = evaluate_at_threshold(y_test, res_bal["y_proba"], sim_threshold)

        # Side-by-side dynamic comparison cards
        sc1, sc2 = st.columns(2, gap="large")
        for col_s, title_s, accent_s, tint_s, sim_m, base_ref in [
            (sc1, "Balanced Logistic Regression", "#C4B5FD", "tinted-lavender", sim_bal, res_bal),
            (sc2, "Standard Logistic Regression", "#93C5FD", "tinted-blue", sim_base, res_base),
        ]:
            with col_s:
                rec_delta = (sim_m["recall"] - base_ref["recall"]) * 100
                prec_delta = (sim_m["precision"] - base_ref["precision"]) * 100
                render_html(
                    f"""
                    <div class="saas-card-inner {tint_s}">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                            <span style="font-size:0.95rem; font-weight:600; color:#F5F5F5;">{title_s}</span>
                            <span class="status-pill accent mono">Threshold {sim_threshold:.2f}</span>
                        </div>
                        <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:10px; margin-bottom:10px;">
                            <div>
                                <div style="font-size:0.74rem; color:#A1A1AA;">Recall</div>
                                <div class="mono" style="font-size:1.3rem; font-weight:700; color:{accent_s};">{sim_m['recall']*100:.2f}%</div>
                                <div style="font-size:0.72rem; color:#71717A;">{rec_delta:+.2f}% vs 0.50</div>
                            </div>
                            <div>
                                <div style="font-size:0.74rem; color:#A1A1AA;">Precision</div>
                                <div class="mono" style="font-size:1.3rem; font-weight:700; color:#F5F5F5;">{sim_m['precision']*100:.2f}%</div>
                                <div style="font-size:0.72rem; color:#71717A;">{prec_delta:+.2f}% vs 0.50</div>
                            </div>
                            <div>
                                <div style="font-size:0.74rem; color:#A1A1AA;">F1-Score</div>
                                <div class="mono" style="font-size:1.3rem; font-weight:700; color:#F5F5F5;">{sim_m['f1_score']:.4f}</div>
                                <div style="font-size:0.72rem; color:#71717A;">Harmonic mean</div>
                            </div>
                        </div>
                        <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:8px; padding-top:8px; border-top:1px solid rgba(255,255,255,0.08); font-size:0.78rem;">
                            <div><span style="color:#71717A;">TP:</span> <strong class="mono" style="color:#4ADE80;">{sim_m['tp']}</strong></div>
                            <div><span style="color:#71717A;">FN:</span> <strong class="mono" style="color:#F87171;">{sim_m['fn']}</strong></div>
                            <div><span style="color:#71717A;">FP:</span> <strong class="mono" style="color:#F5F5F5;">{sim_m['fp']:,}</strong></div>
                            <div><span style="color:#71717A;">TN:</span> <strong class="mono" style="color:#A1A1AA;">{sim_m['tn']:,}</strong></div>
                        </div>
                    </div>
                    """
                )

        st.markdown('<div style="height: 1rem;"></div>', unsafe_allow_html=True)

        # Precision vs Recall + Threshold Sweep chart
        fig_pr_sim = plot_threshold_precision_recall(
            y_test,
            res_base["y_proba"],
            res_bal["y_proba"],
            sim_threshold,
            sim_base,
            sim_bal,
            dark_theme=True,
        )
        st.pyplot(fig_pr_sim)
        plt.close(fig_pr_sim)

        # Dynamic Confusion Matrices at selected threshold
        fig_cm_sim = plot_threshold_confusion_matrices(sim_base, sim_bal, sim_threshold, dark_theme=True)
        st.pyplot(fig_cm_sim)
        plt.close(fig_cm_sim)

        # Threshold Comparison Reference Table
        key_thresholds = sorted(set([0.10, 0.25, 0.50, 0.75, 0.90, round(sim_threshold, 2)]))
        sweep_ref = compute_threshold_sweep(y_test, res_base["y_proba"], res_bal["y_proba"], thresholds=key_thresholds)
        sweep_display = pd.DataFrame(
            {
                "Threshold": [f"{r['threshold']:.2f}{' (Active)' if abs(r['threshold'] - sim_threshold) < 1e-6 else ''}" for _, r in sweep_ref.iterrows()],
                "Balanced Recall": [f"{r['bal_recall']*100:.2f}%" for _, r in sweep_ref.iterrows()],
                "Balanced Precision": [f"{r['bal_precision']*100:.2f}%" for _, r in sweep_ref.iterrows()],
                "Balanced F1": [f"{r['bal_f1']:.4f}" for _, r in sweep_ref.iterrows()],
                "Balanced FP / FN": [f"{int(r['bal_fp']):,} / {int(r['bal_fn'])}" for _, r in sweep_ref.iterrows()],
                "Standard Recall": [f"{r['base_recall']*100:.2f}%" for _, r in sweep_ref.iterrows()],
                "Standard Precision": [f"{r['base_precision']*100:.2f}%" for _, r in sweep_ref.iterrows()],
                "Standard FP / FN": [f"{int(r['base_fp']):,} / {int(r['base_fn'])}" for _, r in sweep_ref.iterrows()],
            }
        )
        st.markdown("#### Threshold Comparison Across Operating Points")
        st.dataframe(sweep_display, width="stretch", hide_index=True)

        ico_thr = get_icon("sliders", 16, "#A5B4FC")
        render_html(
            f"""
            <div class="callout-box info">
                <div class="callout-title" style="color: #93C5FD;">{ico_thr} How Threshold Tuning Affects Fraud Detection</div>
                <div class="callout-body">
                    <strong>Lowering the threshold</strong> (e.g. toward 0.20) flags transactions at lower risk probabilities—increasing <strong>Recall</strong> (fewer missed frauds) while increasing <strong>False Positives</strong>.
                    <strong>Raising the threshold</strong> (e.g. toward 0.85) requires higher confidence before flagging—improving <strong>Precision</strong> and reducing customer friction, at the risk of missing borderline fraud attempts.
                </div>
            </div>
            """
        )


# =========================================================================
# PAGE 4: TEST A TRANSACTION (ANALYZER + EXPLAINABLE AI + HISTORY)
# =========================================================================
elif st.session_state.current_page == "Test a Transaction":
    ensure_tx_session_defaults(df)
    exp_bundle = get_cached_experiment_results(df)
    model_registry = get_model_registry(exp_bundle)

    with st.container():
        st.markdown('<div class="chat-shell">', unsafe_allow_html=True)

        render_html(
            """
            <div class="page-header" style="margin-bottom: 1.15rem;">
                <div class="page-eyebrow">INTERACTIVE RISK ANALYST · EXPLAINABLE AI · HISTORY</div>
                <h1 class="page-title">Test a Transaction</h1>
                <p class="page-subtitle">
                    Inspect dataset samples or enter custom features to compare both models, inspect exact log-odds feature attributions, adjust the decision threshold, and persist analyses to SQLite history.
                </p>
            </div>
            """
        )

        hist_count = get_history_summary(recent_limit=1)["total_analyzed"]
        tab_analyze, tab_history = st.tabs(["Transaction Analyzer & Explainable AI", f"Analysis History ({hist_count})"])

        with tab_analyze:
            # Model & Threshold Controls
            col_m_sel, col_thr_sel = st.columns([1.8, 1.0], gap="medium")
            with col_m_sel:
                selected_model_key = st.radio(
                    "Primary Classification Model",
                    options=list(model_registry.keys()),
                    format_func=lambda k: f"{model_registry[k]['label']} ({model_registry[k]['short_tag']})",
                    key="tx_model_key",
                    horizontal=True,
                )
            with col_thr_sel:
                tx_threshold = st.slider(
                    "Classification Threshold",
                    min_value=0.05,
                    max_value=0.95,
                    step=0.01,
                    key="tx_threshold",
                )
            active_model = model_registry[selected_model_key]

            # Quick Scenario Chips
            st.markdown('<div class="pill-row" style="margin: 0.35rem 0 0.85rem 0;">', unsafe_allow_html=True)
            chip_cols = st.columns([1.2, 1.2, 1.25, 1.2, 1.0])
            chip_specs = [
                ("Fraud #541 (€0.00)", "chip_541", 541),
                ("Fraud #623 (€529.00)", "chip_623", 623),
                ("Fraud #4920 (€239.93)", "chip_4920", 4920),
                ("Legit #0 (€149.62)", "chip_0", 0),
            ]
            for c_col, (c_label, c_key, c_row) in zip(chip_cols[:4], chip_specs):
                with c_col:
                    st.button(
                        c_label,
                        key=c_key,
                        type="secondary",
                        width="stretch",
                        on_click=select_row_and_navigate,
                        args=(c_row, None, True),
                    )
            with chip_cols[4]:
                st.button(
                    "Zero Inputs",
                    key="btn_zero_fields",
                    type="secondary",
                    width="stretch",
                    on_click=zero_tx_fields_cb,
                )
            st.markdown("</div>", unsafe_allow_html=True)

            # Conversational Prompt Input
            prompt_feedback: Optional[Tuple[bool, str]] = None
            with st.form("tx_chat_prompt_form", clear_on_submit=True):
                f_col1, f_col2 = st.columns([4.2, 1.1])
                with f_col1:
                    chat_query = st.text_input(
                        "Ask FraudLens to inspect a transaction",
                        placeholder="Try: 'row 623', 'row 541 with standard model', or 'Amount=2500 Time=406 V14=-6.5'",
                        label_visibility="collapsed",
                        key="tx_chat_input",
                    )
                with f_col2:
                    prompt_submitted = st.form_submit_button("Analyze", width="stretch")

            if prompt_submitted:
                ok, msg = apply_transaction_prompt(chat_query, df, record_history=True)
                prompt_feedback = (ok, msg)
                if ok:
                    st.rerun()

            if prompt_feedback is not None and not prompt_feedback[0]:
                st.warning(prompt_feedback[1])

            # Guided Feature Parameters Editor
            with st.expander("Transaction Parameters & Feature Editor (Time, Amount, V1–V28)", expanded=False):
                col_src_mode, col_src_detail = st.columns([1.1, 1.9])
                with col_src_mode:
                    source_mode = st.radio(
                        "Input Source",
                        ["Preset Scenarios", "Dataset Row Index", "Custom Manual Entry"],
                        key="tx_source_mode",
                    )

                with col_src_detail:
                    if source_mode == "Preset Scenarios":
                        selected_preset_label = st.selectbox(
                            "Pre-Verified Benchmark Transaction",
                            options=list(PRESET_SCENARIOS.keys()),
                            key="tx_preset_choice",
                        )
                        target_idx = PRESET_SCENARIOS[selected_preset_label]
                        source_marker = ("preset", target_idx)
                        if st.session_state.get("tx_source_marker") != source_marker:
                            populate_inputs_from_row(df, target_idx)
                            st.session_state["tx_source_marker"] = source_marker
                            st.session_state["tx_last_prompt"] = f"Analyze {selected_preset_label}"

                        st.button("Reset to Selected Preset", key="btn_reset_preset", type="secondary", on_click=populate_inputs_from_row, args=(df, target_idx))

                    elif source_mode == "Dataset Row Index":
                        custom_row_idx = int(
                            st.number_input(
                                f"Dataset Row Index (0 to {len(df) - 1:,})",
                                min_value=0,
                                max_value=len(df) - 1,
                                step=1,
                                key="tx_custom_row_idx",
                            )
                        )
                        source_marker = ("row", custom_row_idx)
                        if st.session_state.get("tx_source_marker") != source_marker:
                            populate_inputs_from_row(df, custom_row_idx)
                            st.session_state["tx_source_marker"] = source_marker
                            st.session_state["tx_last_prompt"] = f"Analyze dataset row #{custom_row_idx:,}"

                        st.button("Reset to Dataset Row", key="btn_reset_row", type="secondary", on_click=populate_inputs_from_row, args=(df, custom_row_idx))

                    else:
                        st.session_state["tx_source_marker"] = ("manual",)
                        st.session_state["tx_loaded_row_idx"] = None
                        st.session_state["tx_loaded_ground_truth"] = None
                        st.caption("Edit any feature below, or load a starting template:")
                        q1, q2 = st.columns(2)
                        with q1:
                            st.button("Template: Fraud #541", key="btn_load_541", type="secondary", width="stretch", on_click=load_template_cb, args=(541,))
                        with q2:
                            st.button("Template: Legit #0", key="btn_load_0", type="secondary", width="stretch", on_click=load_template_cb, args=(0,))

                col_primary_1, col_primary_2 = st.columns(2)
                with col_primary_1:
                    st.text_input(
                        "Time (seconds from dataset start)",
                        key="tx_field_Time",
                        help="Elapsed seconds since the first recorded transaction (>= 0).",
                    )
                with col_primary_2:
                    st.text_input(
                        "Amount (EUR)",
                        key="tx_field_Amount",
                        help="Transaction value in Euros (>= 0).",
                    )

                pca_groups = [
                    ("PCA Components V1 – V10", [f"V{i}" for i in range(1, 11)], 5),
                    ("PCA Components V11 – V20", [f"V{i}" for i in range(11, 21)], 5),
                    ("PCA Components V21 – V28", [f"V{i}" for i in range(21, 29)], 4),
                ]
                for group_title, group_cols, n_cols in pca_groups:
                    st.markdown(f"<div style='font-size:0.78rem; color:#A1A1AA; font-weight:600; margin:10px 0 4px 0;'>{group_title}</div>", unsafe_allow_html=True)
                    for start in range(0, len(group_cols), n_cols):
                        row_cols = group_cols[start : start + n_cols]
                        grid = st.columns(n_cols)
                        for col_widget, feat_name in zip(grid, row_cols):
                            with col_widget:
                                st.text_input(feat_name, key=f"tx_field_{feat_name}")

            # Validate 30 input features
            raw_feature_inputs = {
                col: st.session_state.get(f"tx_field_{col}", "")
                for col in TRANSACTION_FEATURE_ORDER
            }

            validation_error = None
            validated_df = None
            try:
                validated_df = validate_and_build_transaction_df(raw_feature_inputs)
            except ValueError as err:
                validation_error = str(err)
                st.session_state["tx_last_prediction"] = None

            loaded_row_idx = st.session_state.get("tx_loaded_row_idx")
            ground_truth = None
            source_status_label = "Custom Input"
            if validated_df is not None and loaded_row_idx is not None:
                orig_row = df[TRANSACTION_FEATURE_ORDER].iloc[loaded_row_idx].to_numpy(dtype=np.float64)
                curr_row = validated_df[TRANSACTION_FEATURE_ORDER].iloc[0].to_numpy(dtype=np.float64)
                if np.allclose(orig_row, curr_row, rtol=1e-9, atol=1e-9):
                    ground_truth = int(df["Class"].iloc[loaded_row_idx])
                    source_status_label = f"Dataset Row #{loaded_row_idx:,}"

            if validated_df is not None:
                amt_str = f"€{float(validated_df['Amount'].iloc[0]):,.2f}"
                time_str = f"{float(validated_df['Time'].iloc[0]):,.0f}s"
                user_prompt_display = (
                    f"{st.session_state.get('tx_last_prompt', 'Analyze transaction')} · "
                    f"<span class='mono' style='color:#A1A1AA;'>{source_status_label} · {amt_str} · {time_str} · Thr {tx_threshold:.2f}</span>"
                )
            else:
                user_prompt_display = f"{st.session_state.get('tx_last_prompt', 'Analyze transaction')} · <span style='color:#F87171;'>Invalid Input</span>"

            render_html(
                f"""
                <div class="user-msg-row">
                    <div class="user-msg-bubble">{user_prompt_display}</div>
                </div>
                """
            )

            if validation_error is not None:
                ico_err = get_icon("triangle-alert", 18, "#F87171")
                render_html(
                    f"""
                    <div class="assistant-report-card" style="border-color: rgba(248, 113, 113, 0.3);">
                        <div class="assistant-header">
                            <div class="assistant-identity">
                                <div class="assistant-avatar">{ico_err}</div>
                                <span>FraudLens Risk Analyst</span>
                            </div>
                            <span class="status-pill fraud">Validation Error</span>
                        </div>
                        <div class="callout-box fraud" style="margin: 0;">
                            <div class="callout-title" style="color: #F87171;">Invalid Transaction Parameters</div>
                            <div class="callout-body">
                                {validation_error}<br>
                                Ensure all 30 features are finite numeric values with <code>Time &ge; 0</code> and <code>Amount &ge; 0</code>.
                            </div>
                        </div>
                    </div>
                    """
                )
            else:
                prediction = predict_transaction(
                    model_pipeline=active_model["pipeline"],
                    transaction_input=validated_df,
                    model_key=active_model["key"],
                    model_label=active_model["label"],
                    threshold=tx_threshold,
                )
                explanation = explain_transaction_prediction(
                    model_pipeline=active_model["pipeline"],
                    transaction_input=validated_df,
                    top_k=6,
                )
                st.session_state["tx_last_prediction"] = {
                    "model_key": prediction["model_key"],
                    "input_signature": prediction["input_signature"],
                    "result": prediction,
                }

                pred_class = prediction["predicted_class"]
                pred_label = prediction["prediction_label"]
                fraud_proba = prediction["fraud_probability"]
                proba_pct = fraud_proba * 100 if fraud_proba is not None else 0.0
                proba_pct_str = f"{proba_pct:.2f}%" if fraud_proba is not None else "N/A"
                is_fraud_pred = pred_class == 1

                verdict_pill_cls = "fraud" if is_fraud_pred else "legit"
                verdict_color = "#F87171" if is_fraud_pred else "#4ADE80"
                fill_cls = "progress-fill-fraud" if is_fraud_pred else "progress-fill-legit"
                verdict_icon = get_icon("shield-alert" if is_fraud_pred else "shield-check", 16, verdict_color)
                spark_icon = get_icon("sparkles", 15, "#C4B5FD")

                top_drivers = explanation["top_contributors"][:3]
                driver_phrases = [
                    f"<strong>{d['feature']}</strong> ({d['raw_value']:.2f}, log-odds {d['contribution']:+.2f}) "
                    f"{'elevated risk score' if d['contribution'] > 0 else 'shifted score toward legitimate'}"
                    for d in top_drivers
                ]
                narrative_drivers = "; ".join(driver_phrases)

                if is_fraud_pred:
                    exec_summary = (
                        f"<strong>{prediction['model_label']}</strong> flags this transaction as <strong>Fraud (Class 1)</strong> "
                        f"with a <strong>{proba_pct_str}</strong> estimated fraud probability at threshold <strong>{tx_threshold:.2f}</strong>. "
                        f"Top statistical model drivers: {narrative_drivers}."
                    )
                else:
                    exec_summary = (
                        f"<strong>{prediction['model_label']}</strong> classifies this transaction as <strong>Legitimate (Class 0)</strong> "
                        f"with a <strong>{proba_pct_str}</strong> fraud probability at threshold <strong>{tx_threshold:.2f}</strong>. "
                        f"Top statistical model drivers: {narrative_drivers}."
                    )

                max_abs = max((d["abs_contribution"] for d in explanation["top_contributors"]), default=1.0) or 1.0
                factor_rows_html = []
                for d in explanation["top_contributors"]:
                    is_pos = d["contribution"] >= 0
                    bar_color = "#F87171" if is_pos else "#4ADE80"
                    bar_w = min(100.0, max(6.0, (d["abs_contribution"] / max_abs) * 100.0))
                    raw_fmt = f"{d['raw_value']:.2f}" if abs(d["raw_value"]) < 1000 else f"{d['raw_value']:,.1f}"
                    factor_rows_html.append(
                        f"""
                        <div class="factor-row">
                            <div class="mono" style="font-weight: 600; color: #F5F5F5;">{d['feature']}</div>
                            <div>
                                <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#A1A1AA; margin-bottom:4px;">
                                    <span>Value: <span class="mono" style="color:#E4E4E7;">{raw_fmt}</span> (z = {d['scaled_value']:+.2f})</span>
                                    <span style="color:{bar_color};">{'Increases fraud log-odds' if is_pos else 'Decreases fraud log-odds'}</span>
                                </div>
                                <div class="factor-bar-bg">
                                    <div style="width:{bar_w:.1f}%; height:100%; background:{bar_color}; border-radius:999px;"></div>
                                </div>
                            </div>
                            <div class="mono" style="text-align:right; font-weight:600; color:{bar_color};">{d['contribution']:+.2f}</div>
                        </div>
                        """
                    )

                if ground_truth == 1:
                    gt_badge = '<span class="status-pill fraud">Actual: Fraud (Class 1)</span>'
                    outcome_text = "True Positive — Fraud intercepted." if pred_class == 1 else "False Negative — Missed fraud."
                elif ground_truth == 0:
                    gt_badge = '<span class="status-pill legit">Actual: Legitimate (Class 0)</span>'
                    outcome_text = "True Negative — Legitimate approved." if pred_class == 0 else "False Positive — Flagged for step-up check."
                else:
                    gt_badge = '<span class="status-pill">Custom Input (No Ground Truth)</span>'
                    outcome_text = "Custom edited features; only the 30 validated inputs were passed to the pipelines."

                other_preds = {
                    m_key: predict_transaction(
                        model_pipeline=m_info["pipeline"],
                        transaction_input=validated_df,
                        model_key=m_key,
                        model_label=m_info["label"],
                        threshold=tx_threshold,
                    )
                    for m_key, m_info in model_registry.items()
                }
                bal_p = other_preds["balanced_lr"]
                base_p = other_preds["baseline_lr"]

                render_html(
                    f"""
                    <div class="assistant-report-card">
                        <div class="assistant-header">
                            <div class="assistant-identity">
                                <div class="assistant-avatar">{spark_icon}</div>
                                <span>FraudLens Analysis Report</span>
                                <span class="status-pill accent">{prediction['model_label']}</span>
                            </div>
                            <span class="status-pill {verdict_pill_cls}">{verdict_icon} {pred_label} (Class {pred_class})</span>
                        </div>

                        <p style="font-size: 0.91rem; color: #E4E4E7; line-height: 1.6; margin-bottom: 1.1rem;">
                            {exec_summary}
                        </p>

                        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 1.15rem;">
                            <div class="saas-card-inner">
                                <div class="metric-label"><span>Estimated Fraud Probability</span></div>
                                <div class="metric-value mono" style="font-size: 1.68rem; color: {verdict_color};">{proba_pct_str}</div>
                                <div class="progress-track">
                                    <div class="{fill_cls}" style="width: {min(max(proba_pct, 0.0), 100.0):.2f}%;"></div>
                                </div>
                                <div class="metric-sub" style="margin-top: 6px;">Threshold: <span class="mono">{tx_threshold:.2f}</span> · Logit z = <span class="mono">{explanation['logit']:+.2f}</span></div>
                            </div>

                            <div class="saas-card-inner">
                                <div class="metric-label"><span>Ground-Truth Audit</span>{gt_badge}</div>
                                <div style="font-size: 0.86rem; font-weight: 600; color: #F5F5F5; margin-top: 6px; margin-bottom: 4px;">
                                    {source_status_label}
                                </div>
                                <div style="font-size: 0.8rem; color: #A1A1AA; line-height: 1.5;">
                                    {outcome_text}
                                </div>
                            </div>
                        </div>

                        <div class="saas-card-inner" style="margin-bottom: 1.05rem;">
                            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap:wrap; gap:6px; margin-bottom: 0.6rem;">
                                <span style="font-size: 0.82rem; font-weight: 600; color: #F5F5F5;">Explainable AI: Top Feature Contributions (Log-Odds)</span>
                                <span style="font-size: 0.74rem; color: #71717A;">Intercept: <span class="mono">{explanation['intercept']:+.2f}</span></span>
                            </div>
                            {''.join(factor_rows_html)}
                            <div style="margin-top: 0.75rem; padding-top: 0.6rem; border-top: 1px solid rgba(255,255,255,0.06); font-size: 0.75rem; color: #71717A;">
                                Note: Feature contributions measure how standardized inputs shifted this linear model's log-odds; statistical contributions do not establish real-world causation.
                            </div>
                        </div>

                        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px;">
                            <div class="saas-card-inner {'tinted-lavender' if selected_model_key == 'balanced_lr' else ''}">
                                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                    <span style="font-size:0.78rem; color:#A1A1AA;">Balanced LR</span>
                                    <span class="status-pill {'fraud' if bal_p['predicted_class']==1 else 'legit'}">{bal_p['prediction_label']}</span>
                                </div>
                                <div class="mono" style="font-size:1.08rem; font-weight:600; color:#F5F5F5;">
                                    {bal_p['fraud_probability']*100:.2f}% fraud probability
                                </div>
                            </div>
                            <div class="saas-card-inner {'tinted-blue' if selected_model_key == 'baseline_lr' else ''}">
                                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                    <span style="font-size:0.78rem; color:#A1A1AA;">Standard LR (Baseline)</span>
                                    <span class="status-pill {'fraud' if base_p['predicted_class']==1 else 'legit'}">{base_p['prediction_label']}</span>
                                </div>
                                <div class="mono" style="font-size:1.08rem; font-weight:600; color:#F5F5F5;">
                                    {base_p['fraud_probability']*100:.2f}% fraud probability
                                </div>
                            </div>
                        </div>
                    </div>
                    """
                )

                # Save to SQLite History action + Global Model Coefficients inspector
                save_col1, save_col2 = st.columns([1.4, 2.6])
                with save_col1:
                    if st.button("Save Analysis to History", key="btn_save_history", type="primary", width="stretch"):
                        saved_id = persist_current_tx_to_history(df)
                        if saved_id:
                            st.success(f"Saved as {saved_id}")
                with save_col2:
                    if st.session_state.get("tx_last_saved_id"):
                        st.caption(f"Last persisted analysis ID: `{st.session_state['tx_last_saved_id']}`")

                with st.expander("Global Model Coefficients (Top 10 Features by Standardized Weight)", expanded=False):
                    coef_df = get_model_coefficients(active_model["pipeline"]).head(10)
                    st.dataframe(coef_df, width="stretch", hide_index=True)

        # PHASE 6: ANALYSIS HISTORY TAB
        with tab_history:
            render_html(
                """
                <div class="section-heading">Persisted Transaction Analysis History</div>
                <div class="section-caption">Search, filter, inspect details, or clear past transaction analyses stored in SQLite.</div>
                """
            )

            h_col1, h_col2, h_col3 = st.columns([2.2, 1.3, 0.9])
            with h_col1:
                hist_search = st.text_input("Search history (ID, source, model, amount)", placeholder="e.g. ANL-, Row #541, Balanced...", key="hist_search_input")
            with h_col2:
                hist_filter = st.selectbox("Filter by prediction", ["All", "Fraud", "Legitimate"], key="hist_pred_filter")
            with h_col3:
                st.markdown('<div style="height: 26px;"></div>', unsafe_allow_html=True)
                if st.button("Clear History", key="btn_clear_history", type="secondary", width="stretch"):
                    cleared = clear_analysis_history()
                    st.session_state["tx_last_saved_id"] = None
                    st.info(f"Cleared {cleared} history record(s).")
                    st.rerun()

            records = list_analysis_records(search_query=hist_search, prediction_filter=hist_filter, limit=200)
            if not records:
                render_html(
                    """
                    <div class="callout-box info">
                        <div class="callout-title" style="color: #93C5FD;">No Matching Analysis Records</div>
                        <div class="callout-body">
                            Run an analysis and click <strong>Save Analysis to History</strong> (or submit a query in the Analyzer tab) to store records here.
                        </div>
                    </div>
                    """
                )
            else:
                hist_table = pd.DataFrame(
                    [
                        {
                            "Analysis ID": r["analysis_id"],
                            "Timestamp": r["timestamp"],
                            "Source": r["source_label"],
                            "Amount": f"€{r['transaction_amount']:,.2f}",
                            "Model": r["model_used"],
                            "Prediction": r["prediction_label"],
                            "Probability": f"{r['fraud_probability']*100:.2f}%",
                            "Threshold": f"{r['threshold']:.2f}",
                        }
                        for r in records
                    ]
                )
                st.dataframe(hist_table, width="stretch", hide_index=True, height=260)

                selected_aid = st.selectbox(
                    "Open Analysis Details",
                    options=[r["analysis_id"] for r in records],
                    format_func=lambda aid: next(
                        f"{r['analysis_id']} · {r['prediction_label']} ({r['fraud_probability']*100:.1f}%) · €{r['transaction_amount']:,.2f}"
                        for r in records
                        if r["analysis_id"] == aid
                    ),
                    key="hist_detail_select",
                )
                detail = get_analysis_record(selected_aid)
                if detail is not None:
                    d_is_fraud = detail["predicted_class"] == 1
                    d_pill = "fraud" if d_is_fraud else "legit"
                    factors_html = "".join(
                        f"<li style='margin-bottom:4px;'><span class='mono' style='color:#F5F5F5;'>{f['feature']}</span>: "
                        f"<span class='mono' style='color:{'#F87171' if f['contribution']>=0 else '#4ADE80'};'>{f['contribution']:+.4f}</span> "
                        f"({'toward Fraud' if f['contribution']>=0 else 'toward Legitimate'})</li>"
                        for f in detail.get("top_factors", [])
                    ) or "<li>No feature attribution metadata recorded.</li>"

                    render_html(
                        f"""
                        <div class="saas-card" style="margin-top: 0.6rem;">
                            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:0.75rem;">
                                <div>
                                    <span class="mono" style="font-size:0.95rem; font-weight:700; color:#F5F5F5;">{detail['analysis_id']}</span>
                                    <span style="font-size:0.8rem; color:#71717A; margin-left:10px;">{detail['timestamp']}</span>
                                </div>
                                <span class="status-pill {d_pill}">{detail['prediction_label']} (Class {detail['predicted_class']})</span>
                            </div>
                            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap:10px; font-size:0.84rem; margin-bottom:0.85rem;">
                                <div class="saas-card-inner"><span style="color:#71717A;">Amount:</span> <strong class="mono" style="color:#F5F5F5;">€{detail['transaction_amount']:,.2f}</strong></div>
                                <div class="saas-card-inner"><span style="color:#71717A;">Probability:</span> <strong class="mono" style="color:#F5F5F5;">{detail['fraud_probability']*100:.2f}%</strong></div>
                                <div class="saas-card-inner"><span style="color:#71717A;">Threshold:</span> <strong class="mono" style="color:#F5F5F5;">{detail['threshold']:.2f}</strong></div>
                                <div class="saas-card-inner"><span style="color:#71717A;">Primary Model:</span> <strong style="color:#F5F5F5;">{detail['model_used']}</strong></div>
                            </div>
                            <div style="font-size:0.82rem; color:#A1A1AA; margin-bottom:0.65rem;">
                                Comparison model (<strong style="color:#F5F5F5;">{detail.get('alt_model_label') or 'N/A'}</strong>):
                                <strong>{detail.get('alt_prediction_label') or 'N/A'}</strong>
                                ({f"{detail['alt_fraud_probability']*100:.2f}%" if detail.get('alt_fraud_probability') is not None else 'N/A'})
                            </div>
                            <div style="font-size:0.82rem; font-weight:600; color:#F5F5F5; margin-bottom:0.35rem;">Top Recorded Feature Contributions</div>
                            <ul style="font-size:0.82rem; color:#A1A1AA; padding-left:1.1rem; margin:0;">
                                {factors_html}
                            </ul>
                        </div>
                        """
                    )

        st.markdown("</div>", unsafe_allow_html=True)


# =========================================================================
# PAGE 5: BATCH TRANSACTION SCANNER (PHASE 4)
# =========================================================================
elif st.session_state.current_page == "Batch Scanner":
    render_html(
        """
        <div class="page-header">
            <div class="page-eyebrow">BATCH FRAUD SCORING PIPELINE</div>
            <h1 class="page-title">Batch Transaction Scanner</h1>
            <p class="page-subtitle">
                Upload a CSV of multiple transactions to validate schema integrity, run both trained Logistic Regression pipelines, compare alerts, and export scored results.
            </p>
        </div>
        """
    )

    exp_bundle = get_cached_experiment_results(df)

    # Sample held-out CSV generator (real test-set records, no mock data)
    col_up, col_sample = st.columns([2.4, 1.1], gap="large")
    with col_up:
        uploaded_file = st.file_uploader(
            "Upload Transaction CSV (requires Time, V1–V28, Amount; optional Class is isolated)",
            type=["csv"],
            key="batch_csv_uploader",
        )
    with col_sample:
        sample_batch = pd.concat(
            [
                df[df["Class"] == 1].head(10),
                df[df["Class"] == 0].head(40),
            ],
            axis=0,
        )[TRANSACTION_FEATURE_ORDER]
        st.markdown('<div style="height: 22px;"></div>', unsafe_allow_html=True)
        st.download_button(
            "Download 50-Row Sample CSV",
            data=sample_batch.to_csv(index=False).encode("utf-8"),
            file_name="fraudlens_sample_batch.csv",
            mime="text/csv",
            width="stretch",
        )
        st.caption("Contains 50 real dataset rows without Class labels for quick testing.")

    batch_threshold = st.slider(
        "Batch Classification Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.01,
        key="batch_threshold",
    )

    if uploaded_file is None:
        render_html(
            """
            <div class="callout-box info">
                <div class="callout-title" style="color: #93C5FD;">Ready for Batch CSV Scoring</div>
                <div class="callout-body">
                    Upload a CSV file containing the 30 required columns (<code>Time</code>, <code>V1</code>–<code>V28</code>, <code>Amount</code>). Incompatible schemas are rejected automatically; valid rows are scored identically to model training.
                </div>
            </div>
            """
        )
    else:
        try:
            raw_batch_df = pd.read_csv(uploaded_file)
            prep = validate_and_prepare_batch_df(raw_batch_df)
            batch_out = predict_batch_transactions(
                features_df=prep["features_df"],
                baseline_pipeline=exp_bundle["baseline_model"],
                balanced_pipeline=exp_bundle["balanced_model"],
                threshold=batch_threshold,
                isolated_class=prep["isolated_class"],
            )
        except Exception as batch_err:
            ico_err = get_icon("circle-x", 18, "#F87171")
            render_html(
                f"""
                <div class="callout-box fraud">
                    <div class="callout-title" style="color: #F87171;">{ico_err} Batch CSV Validation Failed</div>
                    <div class="callout-body">{str(batch_err)}</div>
                </div>
                """
            )
            st.stop()

        if prep["skipped_rows_count"] > 0:
            preview_idx = ", ".join(str(i) for i in prep["invalid_row_indices"][:8])
            st.warning(
                f"Skipped {prep['skipped_rows_count']} invalid row(s) containing missing, non-numeric, non-finite, or negative Time/Amount values (sample indices: {preview_idx})."
            )
        if prep["isolated_class"] is not None:
            st.info("Detected a 'Class' column in the uploaded CSV. It was isolated from inference and retained only for post-prediction audit.")

        # Summary KPI Cards
        b1, b2, b3, b4 = st.columns(4)
        batch_cards = [
            ("Total Valid Transactions", f"{batch_out['total_transactions']:,}", f"Uploaded: {prep['total_uploaded_rows']:,} rows", "database", "#93C5FD"),
            ("Balanced LR: Fraud", f"{batch_out['balanced_fraud_count']:,}", f"{batch_out['balanced_fraud_pct']:.2f}% detection rate", "shield-alert", "#F87171"),
            ("Balanced LR: Legitimate", f"{batch_out['balanced_legit_count']:,}", f"{100.0 - batch_out['balanced_fraud_pct']:.2f}% cleared", "shield-check", "#4ADE80"),
            ("Standard LR: Fraud", f"{batch_out['standard_fraud_count']:,}", f"{batch_out['standard_fraud_pct']:.2f}% detection rate", "scale", "#C4B5FD"),
        ]
        for col_b, (lbl, val, sub, ico_name, ico_color) in zip((b1, b2, b3, b4), batch_cards):
            with col_b:
                ico = get_icon(ico_name, 15, ico_color)
                render_html(
                    f"""
                    <div class="saas-card">
                        <div class="metric-label"><span>{lbl}</span>{ico}</div>
                        <div class="metric-value mono" style="font-size: 1.55rem;">{val}</div>
                        <div class="metric-sub">{sub}</div>
                    </div>
                    """
                )

        st.markdown('<div style="height: 1rem;"></div>', unsafe_allow_html=True)

        res_df = batch_out["results_df"]
        flt_col1, flt_col2 = st.columns([2.2, 1.2])
        with flt_col1:
            batch_filter = st.radio(
                "Filter batch predictions",
                [
                    "All Transactions",
                    "Balanced LR: Fraud",
                    "Balanced LR: Legitimate",
                    "Standard LR: Fraud",
                    "Model Disagreements",
                ],
                horizontal=True,
                key="batch_result_filter",
            )

        if batch_filter == "Balanced LR: Fraud":
            filtered_df = res_df[res_df["Balanced_Class"] == 1]
        elif batch_filter == "Balanced LR: Legitimate":
            filtered_df = res_df[res_df["Balanced_Class"] == 0]
        elif batch_filter == "Standard LR: Fraud":
            filtered_df = res_df[res_df["Standard_Class"] == 1]
        elif batch_filter == "Model Disagreements":
            filtered_df = res_df[res_df["Models_Agree"] == "No"]
        else:
            filtered_df = res_df

        with flt_col2:
            st.markdown('<div style="height: 22px;"></div>', unsafe_allow_html=True)
            st.download_button(
                "Download Results as CSV",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="fraudlens_batch_predictions.csv",
                mime="text/csv",
                width="stretch",
            )

        st.dataframe(filtered_df, width="stretch", hide_index=True, height=340)
        st.caption(f"Displaying {len(filtered_df):,} of {len(res_df):,} validated transactions (Threshold = {batch_threshold:.2f}).")


# =========================================================================
# PAGE 6: HELP
# =========================================================================
elif st.session_state.current_page == "Help":
    render_html(
        """
        <div class="page-header">
            <div class="page-eyebrow">DOCUMENTATION & REFERENCE</div>
            <h1 class="page-title">Help & Methodology</h1>
            <p class="page-subtitle">
                Research context, mathematical formulations, leakage-prevention architecture, and evaluation Q&A.
            </p>
        </div>
        """
    )

    tab_proj, tab_viva, tab_stack = st.tabs(["Project Overview", "Viva Questions & Answers", "Architecture & Stack"])

    with tab_proj:
        col_h1, col_h2 = st.columns(2, gap="large")
        with col_h1:
            render_html(
                """
                <div class="saas-card">
                    <div class="section-heading" style="margin-bottom: 0.6rem;">Research Summary</div>
                    <ul style="font-size: 0.88rem; color: #A1A1AA; line-height: 1.75; padding-left: 1.1rem; margin: 0;">
                        <li><strong style="color:#F5F5F5;">Dataset:</strong> Kaggle European Credit Card Fraud (284,807 transactions, 30 numerical features).</li>
                        <li><strong style="color:#F5F5F5;">Target:</strong> Binary <code>Class</code> (<code>0</code> Legitimate, <code>1</code> Fraudulent).</li>
                        <li><strong style="color:#F5F5F5;">Imbalance Ratio:</strong> 1 fraud per 577.88 legitimate transactions (0.1727%).</li>
                        <li><strong style="color:#F5F5F5;">Research Question:</strong> How does cost-sensitive class weighting affect fraud detection compared with unweighted Logistic Regression on the same held-out split?</li>
                    </ul>
                </div>
                """
            )
        with col_h2:
            render_html(
                """
                <div class="saas-card">
                    <div class="section-heading" style="margin-bottom: 0.6rem;">Key Experimental Findings</div>
                    <p style="font-size: 0.88rem; color: #A1A1AA; line-height: 1.65;">
                        On the identical 56,962-transaction held-out test split (98 fraud cases), enabling <code>class_weight='balanced'</code> increases Recall from <strong style="color:#F5F5F5;">63.27%</strong> to <strong style="color:#4ADE80;">91.84%</strong> (+28.57 percentage points), cutting missed fraud incidents from <strong style="color:#F87171;">36</strong> down to <strong style="color:#4ADE80;">8</strong>.
                    </p>
                </div>
                """
            )

    with tab_viva:
        st.markdown("#### Viva Defense Questions & Answers")

        with st.expander("Q1: Why choose Logistic Regression instead of Deep Learning or Random Forest?"):
            st.markdown(
                """
                1. **Isolated Scientific Comparison**: Directly isolates the mathematical effect of cost-sensitive class weighting in the loss function without confounding ensemble or depth hyperparameters.
                2. **Explainability & Auditability**: Each prediction decomposes into exact additive feature log-odds contributions ($z = b + \\sum w_i x_{\\text{scaled}, i}$), supporting transparent reason codes.
                3. **Sub-millisecond Inference**: Lightweight dot-product inference aligns with high-throughput payment authorization networks.
                """
            )

        with st.expander("Q2: How does `class_weight='balanced'` work mathematically?"):
            st.markdown(
                """
                Scikit-learn computes class weights inversely proportional to class frequency:
                $$w_j = \\frac{N}{2 \\times N_j}$$
                For the training split ($N = 227,845$, $N_0 = 227,451$, $N_1 = 394$):
                - **Legitimate ($w_0$)**: $\\approx 0.5008$
                - **Fraudulent ($w_1$)**: $\\approx 289.1434$

                Missed fraud cases are penalized **~577× more heavily** in the cross-entropy objective, shifting the decision boundary to recover rare positives.
                """
            )

        with st.expander("Q3: Why did Precision drop from 82.67% to 6.10% with Balanced Logistic Regression?"):
            st.markdown(
                """
                Under 0.17% prevalence, catching 90 of 98 frauds increases False Positives from 13 to 1,386 across 56,864 legitimate test transactions (a 2.4% false positive rate):
                $$\\text{Precision} = \\frac{90}{90 + 1,386} = 6.10\\%$$
                In practice, false alarms trigger low-cost step-up verification (e.g., 2FA OTP), whereas missed frauds cause direct financial chargeback losses.
                """
            )

        with st.expander("Q4: Why is PR-AUC more informative than ROC-AUC on imbalanced data?"):
            st.markdown(
                """
                ROC-AUC uses False Positive Rate ($\\frac{FP}{TN + FP}$), where a massive $TN = 55,478$ keeps FPR tiny even with over a thousand false alarms. **PR-AUC** evaluates Precision ($\\frac{TP}{TP + FP}$) against Recall, directly surfacing false-alarm volume.
                """
            )

        with st.expander("Q5: How is data leakage prevented across the pipeline?"):
            st.markdown(
                """
                1. **Stratified Split First**: 80/20 stratified partitioning runs before any scaling or modeling.
                2. **Pipeline Encapsulation**: `StandardScaler` is fitted strictly inside `Pipeline` on `X_train` only.
                3. **Untouched Test Set**: No resampling or SMOTE is ever applied to `X_test`.
                """
            )

        with st.expander("Q6: How does the Transaction Analyzer isolate the ground-truth `Class` label?"):
            st.markdown(
                """
                `validate_and_build_transaction_df` and `validate_and_prepare_batch_df` explicitly isolate or reject `Class` before model ingestion, ensuring only the 30 numerical features (`Time`, `V1`–`V28`, `Amount`) enter the scikit-learn pipelines.
                """
            )

    with tab_stack:
        render_html(
            """
            <div class="saas-card">
                <div class="section-heading" style="margin-bottom: 0.6rem;">Software Architecture & Dependencies</div>
                <ul style="font-size: 0.88rem; color: #A1A1AA; line-height: 1.75; padding-left: 1.1rem; margin: 0;">
                    <li><strong style="color:#F5F5F5;">Data Ingestion (<code>data_utils.py</code>):</strong> Schema validation, integrity checks, and stratified preprocessing helpers.</li>
                    <li><strong style="color:#F5F5F5;">ML Pipeline & Threshold/Batch Engine (<code>model.py</code>):</strong> Scikit-learn Pipelines, vectorized threshold simulation, batch CSV validation/scoring, and exact log-odds feature attribution.</li>
                    <li><strong style="color:#F5F5F5;">Persistence (<code>history_db.py</code>):</strong> Built-in SQLite storage for transaction analysis history and live Overview telemetry.</li>
                    <li><strong style="color:#F5F5F5;">Application Layer (<code>app.py</code>):</strong> Streamlit 1.50 SaaS interface with conversational transaction inspection, simulator, and batch scanner.</li>
                    <li><strong style="color:#F5F5F5;">Iconography (<code>icons.py</code>):</strong> Self-contained Lucide outline SVG system.</li>
                </ul>
            </div>
            """
        )
