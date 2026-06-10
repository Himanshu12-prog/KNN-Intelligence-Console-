"""
KNN Intelligence Console — Premium Dark Theme
---------------------------------------------
Model: KNeighborsClassifier(n_neighbors=1, metric='euclidean')
Inputs: 72 numerical features (standardized, mean ~ 0)
Output: 3 classes (0, 1, 2)
Training samples: 384
"""

from __future__ import annotations

import io
import json
import math
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="KNN Intelligence Console",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).parent / "knn_model.pkl"

# ---------------------------------------------------------------------------
# Custom CSS — Premium dark theme, glassmorphism, editorial typography
# ---------------------------------------------------------------------------
st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;600;700;800&family=Merriweather:wght@400;700;900&family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">

    <style>
    :root {
        --bg-base:     #0F1117;
        --bg-elev-1:   #161922;
        --bg-elev-2:   #1c2030;
        --border:      rgba(255,255,255,0.08);
        --border-soft: rgba(255,255,255,0.04);
        --text:        #f5f6fa;
        --text-muted:  #9aa3b2;
        --text-faint:  #6b7385;
        --accent:      #c9a86a;          /* soft champagne gold */
        --accent-2:    #8b6cf2;          /* premium violet */
        --success:     #4ade80;
        --shadow-lg:   0 30px 60px -20px rgba(0,0,0,0.6);
        --shadow-md:   0 10px 30px -12px rgba(0,0,0,0.45);
    }

    /* Base */
    html, body, .stApp {
        background:
            radial-gradient(1200px 600px at 12% -10%, rgba(139,108,242,0.10), transparent 60%),
            radial-gradient(900px 500px at 95% 0%,   rgba(201,168,106,0.08), transparent 55%),
            var(--bg-base) !important;
        color: var(--text) !important;
    }
    .stApp, .stMarkdown, p, span, div, label, input, textarea, button {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Hide default Streamlit chrome */
    #MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }
    .block-container { padding-top: 1.5rem; padding-bottom: 5rem; max-width: 1320px; }

    /* ---------- Sidebar (glassmorphism) ---------- */
    section[data-testid="stSidebar"] {
        background: rgba(22, 25, 34, 0.55) !important;
        backdrop-filter: blur(24px) saturate(140%);
        -webkit-backdrop-filter: blur(24px) saturate(140%);
        border-right: 1px solid var(--border) !important;
        box-shadow: var(--shadow-lg);
    }
    section[data-testid="stSidebar"] * { color: var(--text) !important; }
    section[data-testid="stSidebar"] .block-container { padding-top: 2rem; }
    section[data-testid="stSidebar"] h3 {
        font-family: 'Playfair Display', serif !important;
        font-weight: 600; font-size: 22px; letter-spacing: -0.01em;
        margin-bottom: 6px;
    }
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: var(--text-muted) !important; font-size: 13px;
    }

    /* ---------- Hero header ---------- */
    .hero {
        position: relative; overflow: hidden;
        padding: 48px 56px;
        border-radius: 24px;
        background:
            radial-gradient(800px 300px at 85% 0%, rgba(201,168,106,0.18), transparent 60%),
            linear-gradient(135deg, rgba(28,32,48,0.95) 0%, rgba(18,20,28,0.95) 100%);
        border: 1px solid var(--border);
        box-shadow: var(--shadow-lg);
        margin-bottom: 40px;
    }
    .hero .eyebrow {
        font-family: 'Inter', sans-serif; font-size: 12px; font-weight: 500;
        letter-spacing: 0.24em; text-transform: uppercase; color: var(--accent);
        margin-bottom: 14px;
    }
    .hero h1 {
        font-family: 'Times New Roman', 'Playfair Display', serif !important;
        font-weight: 700; font-size: 56px; line-height: 1.05;
        letter-spacing: -0.02em; color: var(--text); margin: 0;
    }
    .hero h1 em {
        font-style: italic; font-weight: 500; color: var(--accent);
    }
    .hero p.lede {
        font-family: 'Merriweather', serif; font-size: 17px; line-height: 1.6;
        color: var(--text-muted); margin: 18px 0 0 0; max-width: 720px;
    }
    .hero .meta-row {
        display:flex; gap: 28px; flex-wrap: wrap;
        margin-top: 30px; padding-top: 24px;
        border-top: 1px solid var(--border-soft);
    }
    .hero .meta { display:flex; flex-direction:column; gap: 4px; }
    .hero .meta .k { font-size: 11px; letter-spacing: 0.16em; text-transform: uppercase;
                     color: var(--text-faint); font-weight: 500; }
    .hero .meta .v { font-family: 'Playfair Display', serif; font-size: 22px;
                     font-weight: 600; color: var(--text); }
    .hero .status-pill {
        position: absolute; top: 32px; right: 40px;
        display:inline-flex; align-items:center; gap: 8px;
        padding: 8px 14px; border-radius: 999px;
        background: rgba(74,222,128,0.10); border: 1px solid rgba(74,222,128,0.30);
        color: var(--success); font-size: 12px; font-weight: 500;
    }
    .hero .status-pill .dot { width: 7px; height: 7px; border-radius: 50%;
                              background: var(--success); box-shadow: 0 0 10px var(--success); }

    /* ---------- Section headings ---------- */
    .section-title {
        font-family: 'Playfair Display', serif !important;
        font-size: 32px; font-weight: 600; letter-spacing: -0.015em;
        color: var(--text); margin: 48px 0 8px 0;
    }
    .section-sub {
        font-family: 'Merriweather', serif;
        font-size: 15px; line-height: 1.6; color: var(--text-muted);
        margin-bottom: 24px; max-width: 760px;
    }

    /* ---------- Cards ---------- */
    .card {
        background: linear-gradient(180deg, rgba(28,32,48,0.7) 0%, rgba(22,25,34,0.7) 100%);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 26px 28px;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        box-shadow: var(--shadow-md);
        margin-bottom: 18px;
        transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
    }
    .card:hover {
        transform: translateY(-2px);
        border-color: rgba(201,168,106,0.25);
        box-shadow: 0 18px 40px -16px rgba(0,0,0,0.55);
    }
    .card h4 {
        font-family: 'Inter', sans-serif;
        font-size: 11px; font-weight: 600; color: var(--text-faint);
        text-transform: uppercase; letter-spacing: 0.16em;
        margin: 0 0 14px 0;
    }
    .card .value {
        font-family: 'Playfair Display', serif;
        font-size: 38px; font-weight: 600; color: var(--text);
        letter-spacing: -0.02em; line-height: 1;
    }
    .card .delta {
        font-size: 13px; color: var(--text-muted); margin-top: 10px;
    }
    .card-title {
        font-family: 'Merriweather', serif;
        font-size: 20px; font-weight: 700; color: var(--text);
        margin: 0 0 14px 0; letter-spacing: -0.005em;
    }

    /* ---------- Inputs ---------- */
    .stNumberInput input, .stTextInput input, .stFileUploader, .stSelectbox div {
        background: rgba(15,17,23,0.6) !important;
        color: var(--text) !important;
        border-radius: 10px !important;
        border: 1px solid var(--border) !important;
        font-size: 15px !important;
        font-family: 'Inter', sans-serif !important;
    }
    .stNumberInput input:focus, .stTextInput input:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 3px rgba(201,168,106,0.18) !important;
    }
    .stNumberInput label, .stTextInput label, label {
        font-family: 'Inter', sans-serif !important;
        font-size: 13px !important; color: var(--text-muted) !important;
        font-weight: 500 !important; letter-spacing: 0.01em;
    }
    /* Number input plus/minus */
    .stNumberInput button {
        background: rgba(255,255,255,0.04) !important;
        border-color: var(--border) !important; color: var(--text-muted) !important;
    }

    /* ---------- Tabs ---------- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px; background: rgba(22,25,34,0.6); padding: 6px;
        border-radius: 14px; border: 1px solid var(--border);
        backdrop-filter: blur(12px);
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent; border-radius: 9px; padding: 10px 18px;
        font-size: 13px; font-weight: 500; color: var(--text-muted);
        font-family: 'Inter', sans-serif;
        transition: all .2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover { color: var(--text); }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(180deg, rgba(201,168,106,0.18), rgba(201,168,106,0.08)) !important;
        color: var(--accent) !important;
        border: 1px solid rgba(201,168,106,0.25);
        box-shadow: 0 4px 12px rgba(201,168,106,0.08);
    }

    /* ---------- Buttons ---------- */
    .stButton > button {
        background: linear-gradient(135deg, var(--accent) 0%, #b89559 100%);
        color: #1a1408; border: none;
        border-radius: 11px; padding: 12px 22px;
        font-family: 'Inter', sans-serif;
        font-weight: 600; font-size: 14px; letter-spacing: 0.01em;
        box-shadow: 0 8px 22px -8px rgba(201,168,106,0.45);
        transition: all .2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 14px 30px -10px rgba(201,168,106,0.55);
        filter: brightness(1.05);
    }
    .stDownloadButton > button {
        background: rgba(255,255,255,0.04); color: var(--text);
        border: 1px solid var(--border);
        border-radius: 11px; padding: 12px 22px;
        font-family: 'Inter', sans-serif;
        font-weight: 500; font-size: 14px;
        transition: all .2s ease;
    }
    .stDownloadButton > button:hover {
        background: rgba(255,255,255,0.08); border-color: var(--accent);
        color: var(--accent);
    }

    /* ---------- Prediction hero ---------- */
    .pred-hero {
        position: relative; overflow: hidden;
        background:
            radial-gradient(500px 200px at 0% 0%, rgba(139,108,242,0.20), transparent 70%),
            linear-gradient(135deg, #1a1d2a 0%, #0f1117 100%);
        border: 1px solid var(--border);
        padding: 40px 44px; border-radius: 22px;
        box-shadow: var(--shadow-lg);
    }
    .pred-hero .label {
        font-family: 'Inter', sans-serif;
        font-size: 11px; text-transform: uppercase; letter-spacing: 0.24em;
        color: var(--accent); font-weight: 500;
    }
    .pred-hero .class-name {
        font-family: 'Playfair Display', serif;
        font-size: 64px; font-weight: 700; letter-spacing: -0.03em;
        color: var(--text); margin-top: 12px; line-height: 1;
    }
    .pred-hero .conf {
        display:inline-flex; align-items:center; gap:10px; margin-top: 22px;
        padding: 10px 18px; border-radius: 999px;
        background: rgba(255,255,255,0.05); border: 1px solid var(--border);
        font-family: 'Inter', sans-serif;
        font-size: 13px; color: var(--text-muted); font-weight: 500;
    }
    .pred-hero .conf .num { color: var(--accent); font-weight: 600; }

    /* ---------- Empty state ---------- */
    .empty {
        text-align:center; padding: 72px 24px;
        background: rgba(22,25,34,0.5);
        border: 1px dashed var(--border);
        border-radius: 18px; color: var(--text-muted);
        backdrop-filter: blur(8px);
    }
    .empty .icon {
        font-family: 'Playfair Display', serif;
        font-size: 48px; color: var(--accent); margin-bottom: 14px;
        opacity: 0.6;
    }
    .empty .title {
        font-family: 'Merriweather', serif;
        font-size: 22px; font-weight: 700; color: var(--text);
    }
    .empty .desc {
        font-family: 'Inter', sans-serif;
        font-size: 15px; margin-top: 8px; color: var(--text-muted);
        max-width: 480px; margin-left:auto; margin-right:auto; line-height: 1.6;
    }

    /* ---------- Progress ---------- */
    .stProgress > div > div > div {
        background: rgba(255,255,255,0.06);
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, var(--accent) 0%, #e8c98d 100%);
    }

    /* ---------- Dataframe ---------- */
    .stDataFrame, [data-testid="stDataFrame"] {
        border-radius: 12px; overflow: hidden;
        border: 1px solid var(--border);
    }
    [data-testid="stDataFrame"] * { font-family: 'Inter', sans-serif !important; }

    /* ---------- Toggle ---------- */
    [data-testid="stWidgetLabel"] p { color: var(--text-muted); font-size: 13px; }

    /* ---------- Charts container alignment ---------- */
    [data-testid="stVerticalBlock"] > [style*="height"] {
        background: transparent !important;
    }

    /* ---------- File uploader ---------- */
    [data-testid="stFileUploader"] section {
        background: rgba(15,17,23,0.5);
        border: 1px dashed var(--border);
        border-radius: 12px;
    }
    [data-testid="stFileUploader"] section:hover { border-color: var(--accent); }
    [data-testid="stFileUploader"] * { color: var(--text-muted) !important; }

    /* ---------- Alerts ---------- */
    .stAlert {
        background: rgba(22,25,34,0.7) !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        color: var(--text) !important;
        backdrop-filter: blur(8px);
    }

    /* ---------- Footer ---------- */
    .foot {
        font-family: 'Inter', sans-serif;
        color: var(--text-faint); font-size: 12px;
        text-align:center; margin-top: 56px;
        padding-top: 24px; border-top: 1px solid var(--border-soft);
    }
    .foot span.brand {
        font-family: 'Playfair Display', serif;
        color: var(--accent); font-style: italic;
    }

    /* Subtle fade-in for cards */
    @keyframes rise {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .card, .hero, .pred-hero, .empty { animation: rise .5s ease both; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        return None, "Model file 'knn_model.pkl' was not found next to app.py."
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:  # noqa: BLE001
        return None, f"Failed to load model: {exc}"
    return model, None


model, load_err = load_model()

if model is None:
    st.error(load_err)
    st.stop()

# ---- Introspect model ------------------------------------------------------
n_features: int = int(getattr(model, "n_features_in_", 72))
classes_raw = getattr(model, "classes_", np.arange(3))
n_classes = len(classes_raw)
k_value = int(getattr(model, "n_neighbors", 1))
metric = str(getattr(model, "effective_metric_", getattr(model, "metric", "euclidean")))
weights = str(getattr(model, "weights", "uniform"))
fit_X = getattr(model, "_fit_X", None)
fit_y = getattr(model, "_y", None)
n_train = int(fit_X.shape[0]) if fit_X is not None else 0

if hasattr(model, "feature_names_in_") and getattr(model, "feature_names_in_") is not None:
    feature_names = list(model.feature_names_in_)
else:
    feature_names = [f"Feature {i + 1:02d}" for i in range(n_features)]

if fit_X is not None:
    feat_mean = fit_X.mean(axis=0)
    feat_std = fit_X.std(axis=0)
    feat_min = fit_X.min(axis=0)
    feat_max = fit_X.max(axis=0)
else:
    feat_mean = np.zeros(n_features)
    feat_std = np.ones(n_features)
    feat_min = np.full(n_features, -5.0)
    feat_max = np.full(n_features, 5.0)

# ---------------------------------------------------------------------------
# Sidebar — Glassmorphic floating navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Workspace")
    st.caption("Refine how the model surfaces results.")

    st.markdown(" ")
    st.markdown("**◇  Class labels**")
    default_class_labels = [f"Class {chr(65 + i)}" for i in range(n_classes)]
    class_labels: list[str] = []
    for i, raw in enumerate(classes_raw):
        class_labels.append(
            st.text_input(
                f"Label for class {raw}",
                value=default_class_labels[i],
                key=f"class_label_{i}",
            )
        )

    st.markdown("---")
    st.markdown("**◆  Input behavior**")
    use_training_mean = st.toggle(
        "Pre-fill with training mean", value=True,
        help="Start each feature at the mean of the training distribution.",
    )
    show_advanced = st.toggle("Show feature statistics", value=False)

    st.markdown("---")
    st.markdown("**✦  Model**")
    st.caption(
        f"K-Nearest Neighbors\n\n"
        f"k = {k_value} · {metric}\n\n"
        f"{n_train} samples · {n_features} features · {n_classes} classes"
    )

# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
      <div class="status-pill"><span class="dot"></span> Model online</div>
      <div class="eyebrow">KNN Intelligence Console</div>
      <h1>Classify with the <em>nearest signal</em><br/>in your training space.</h1>
      <p class="lede">
        A premium analytics workspace built around your K-Nearest Neighbors classifier.
        Inspect the model, shape an input vector across 72 dimensions, and read off the
        decision with full transparency into the neighbors that drove it.
      </p>
      <div class="meta-row">
        <div class="meta"><span class="k">Algorithm</span><span class="v">KNN · k = {k_value}</span></div>
        <div class="meta"><span class="k">Metric</span><span class="v">{metric.title()}</span></div>
        <div class="meta"><span class="k">Features</span><span class="v">{n_features}</span></div>
        <div class="meta"><span class="k">Classes</span><span class="v">{n_classes}</span></div>
        <div class="meta"><span class="k">Training set</span><span class="v">{n_train}</span></div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Section 1 — Model overview dashboard
# ---------------------------------------------------------------------------
st.markdown('<div class="section-title">Model overview</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">A snapshot of the deployed estimator and the distribution of '
    'the data it learned from.</div>',
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f'<div class="card"><h4>Algorithm</h4><div class="value">KNN</div>'
        f'<div class="delta">k = {k_value} · {weights} weights</div></div>',
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f'<div class="card"><h4>Input features</h4><div class="value">{n_features}</div>'
        f'<div class="delta">numerical · standardized</div></div>',
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f'<div class="card"><h4>Output classes</h4><div class="value">{n_classes}</div>'
        f'<div class="delta">{", ".join(class_labels)}</div></div>',
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f'<div class="card"><h4>Training samples</h4><div class="value">{n_train}</div>'
        f'<div class="delta">{metric} distance</div></div>',
        unsafe_allow_html=True,
    )

if fit_y is not None:
    counts = pd.Series(fit_y).value_counts().sort_index()
    dist_df = pd.DataFrame(
        {"Class": [class_labels[i] for i in counts.index], "Samples": counts.values}
    )
    co1, co2 = st.columns([2, 1])
    with co1:
        st.markdown('<div class="card"><div class="card-title">Training class distribution</div>',
                    unsafe_allow_html=True)
        st.bar_chart(dist_df.set_index("Class"), height=240, color="#c9a86a")
        st.markdown("</div>", unsafe_allow_html=True)
    with co2:
        st.markdown('<div class="card"><div class="card-title">Sample balance</div>',
                    unsafe_allow_html=True)
        st.dataframe(dist_df, hide_index=True, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Section 2 — Feature input workspace
# ---------------------------------------------------------------------------
st.markdown('<div class="section-title">Feature input workspace</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">All 72 inputs are grouped into 9 tabs of 8. Search to jump to a '
    'feature, upload a CSV row to auto-fill, or load a random training sample to explore the '
    'decision space.</div>',
    unsafe_allow_html=True,
)

if "feature_values" not in st.session_state or len(st.session_state.feature_values) != n_features:
    base = feat_mean if use_training_mean else np.zeros(n_features)
    st.session_state.feature_values = [float(v) for v in base]

tb1, tb2, tb3, tb4 = st.columns([2.4, 1.8, 1, 1])
with tb1:
    search = st.text_input("Search feature", placeholder="Search a feature (e.g. Feature 14)",
                           label_visibility="collapsed")
with tb2:
    uploaded = st.file_uploader("Upload CSV row", type=["csv"], label_visibility="collapsed")
with tb3:
    if st.button("Reset", use_container_width=True):
        base = feat_mean if use_training_mean else np.zeros(n_features)
        st.session_state.feature_values = [float(v) for v in base]
        st.rerun()
with tb4:
    if st.button("Sample row", use_container_width=True):
        if fit_X is not None:
            idx = int(np.random.randint(0, fit_X.shape[0]))
            st.session_state.feature_values = [float(v) for v in fit_X[idx]]
            st.toast(f"Loaded training row #{idx} (class {class_labels[int(fit_y[idx])]})")
            st.rerun()

if uploaded is not None:
    try:
        df_up = pd.read_csv(uploaded, header=None)
        flat = df_up.values.flatten()[:n_features]
        if len(flat) >= n_features:
            st.session_state.feature_values = [float(v) for v in flat[:n_features]]
            st.success(f"Loaded {n_features} values from {uploaded.name}")
        else:
            st.warning(f"CSV contained only {len(flat)} values; expected {n_features}.")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not parse CSV: {exc}")

arr = np.array(st.session_state.feature_values, dtype=float)
nonzero_ratio = float(np.mean(np.abs(arr - feat_mean) > 1e-9))
st.markdown(
    f'<div style="font-family:Inter;font-size:13px;color:var(--text-muted);'
    f'margin:14px 0 8px 0;">'
    f'<span style="color:var(--accent);font-weight:600;">{int(nonzero_ratio * n_features)}</span> '
    f'of {n_features} features modified from default</div>',
    unsafe_allow_html=True,
)
st.progress(nonzero_ratio)

group_size = 8
n_groups = math.ceil(n_features / group_size)
tab_labels = [f"{g * group_size + 1:02d} – {min((g + 1) * group_size, n_features):02d}" for g in range(n_groups)]
tabs = st.tabs(tab_labels)

search_lower = search.strip().lower()

for g, tab in enumerate(tabs):
    with tab:
        start = g * group_size
        end = min(start + group_size, n_features)
        cols = st.columns(4)
        for j, idx in enumerate(range(start, end)):
            name = feature_names[idx]
            if search_lower and search_lower not in name.lower():
                continue
            with cols[j % 4]:
                lo = float(feat_min[idx]) - abs(float(feat_std[idx])) * 1.5
                hi = float(feat_max[idx]) + abs(float(feat_std[idx])) * 1.5
                val = st.number_input(
                    name,
                    min_value=float(lo),
                    max_value=float(hi),
                    value=float(st.session_state.feature_values[idx]),
                    step=float(max(feat_std[idx], 0.01)) / 5,
                    format="%.4f",
                    key=f"feat_{idx}",
                )
                st.session_state.feature_values[idx] = float(val)
                if show_advanced:
                    st.caption(
                        f"μ {feat_mean[idx]:+.2f} · σ {feat_std[idx]:.2f} · "
                        f"range [{feat_min[idx]:+.2f}, {feat_max[idx]:+.2f}]"
                    )

# ---------------------------------------------------------------------------
# Section 3 — Prediction
# ---------------------------------------------------------------------------
st.markdown('<div class="section-title">Prediction analytics</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Run the classifier on the current input vector and inspect the '
    'nearest neighbors that drove the decision.</div>',
    unsafe_allow_html=True,
)

run_col, _ = st.columns([1, 5])
with run_col:
    run = st.button("Run prediction", use_container_width=True)

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

if run:
    with st.spinner("Computing nearest neighbors..."):
        x = np.array(st.session_state.feature_values, dtype=float).reshape(1, -1)
        pred_idx = int(model.predict(x)[0])
        if fit_X is not None and fit_y is not None:
            dists = np.linalg.norm(fit_X - x, axis=1)
            per_class_min = np.array(
                [dists[fit_y == cls].min() if np.any(fit_y == cls) else np.inf
                 for cls in classes_raw]
            )
            inv = 1.0 / (per_class_min + 1e-6)
            probs = inv / inv.sum()
            k_show = min(5, len(dists))
            nn_idx = np.argsort(dists)[:k_show]
            neighbors_df = pd.DataFrame(
                {
                    "Rank": range(1, k_show + 1),
                    "Training row": nn_idx,
                    "Distance": np.round(dists[nn_idx], 4),
                    "Class": [class_labels[int(fit_y[i])] for i in nn_idx],
                }
            )
        else:
            probs = model.predict_proba(x)[0]
            neighbors_df = None

        st.session_state.last_prediction = {
            "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "pred_idx": pred_idx,
            "pred_label": class_labels[pred_idx],
            "probabilities": probs.tolist(),
            "class_labels": class_labels,
            "input_vector": st.session_state.feature_values,
            "neighbors": neighbors_df.to_dict(orient="records") if neighbors_df is not None else [],
        }

pred = st.session_state.last_prediction

if pred is None:
    st.markdown(
        '<div class="empty">'
        '<div class="icon">◇</div>'
        '<div class="title">Awaiting your input vector</div>'
        '<div class="desc">Adjust the feature inputs above and run a prediction to see the '
        'classification, confidence and the training neighbors that shaped it.</div>'
        '</div>',
        unsafe_allow_html=True,
    )
else:
    top_prob = float(pred["probabilities"][pred["pred_idx"]])
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown(
            f"""
            <div class="pred-hero">
                <div class="label">Predicted class</div>
                <div class="class-name">{pred["pred_label"]}</div>
                <div class="conf">Confidence · <span class="num">{top_prob * 100:.1f}%</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        prob_df = pd.DataFrame(
            {"Class": pred["class_labels"], "Probability": pred["probabilities"]}
        ).set_index("Class")
        st.markdown('<div class="card"><div class="card-title">Probability distribution</div>',
                    unsafe_allow_html=True)
        st.bar_chart(prob_df, height=260, color="#c9a86a")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card"><div class="card-title">Result summary</div>',
                    unsafe_allow_html=True)
        summary_df = pd.DataFrame(
            [
                {"Metric": "Predicted class", "Value": pred["pred_label"]},
                {"Metric": "Confidence", "Value": f"{top_prob * 100:.2f}%"},
                {"Metric": "Algorithm", "Value": f"KNN (k={k_value})"},
                {"Metric": "Distance metric", "Value": metric},
                {"Metric": "Timestamp", "Value": pred["timestamp"]},
            ]
        )
        st.dataframe(summary_df, hide_index=True, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        if pred["neighbors"]:
            st.markdown('<div class="card"><div class="card-title">Nearest neighbors</div>',
                        unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(pred["neighbors"]), hide_index=True, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-title" style="font-size:24px;margin-top:36px;">Export</div>',
                unsafe_allow_html=True)
    e1, e2 = st.columns(2)
    with e1:
        json_payload = json.dumps(pred, indent=2)
        st.download_button(
            "Download prediction (JSON)",
            data=json_payload,
            file_name=f"prediction_{pred['timestamp'].replace(':', '-')}.json",
            mime="application/json",
            use_container_width=True,
        )
    with e2:
        csv_buf = io.StringIO()
        pd.DataFrame(
            {"feature": feature_names, "value": pred["input_vector"]}
        ).to_csv(csv_buf, index=False)
        st.download_button(
            "Download input vector (CSV)",
            data=csv_buf.getvalue(),
            file_name=f"input_{pred['timestamp'].replace(':', '-')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

st.markdown(
    '<div class="foot"><span class="brand">KNN Intelligence Console</span> · '
    f"luxury analytics workspace · model loaded from {MODEL_PATH.name}</div>",
    unsafe_allow_html=True,
)
