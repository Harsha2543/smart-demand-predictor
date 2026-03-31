import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_absolute_error, r2_score, mean_squared_error, accuracy_score
)
import io

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bike Demand ML",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Minimal CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Cards */
.metric-card {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.15);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.5rem;
}
.metric-label {
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    opacity: 0.55;
    margin-bottom: 0.3rem;
    font-family: 'DM Mono', monospace;
}
.metric-value {
    font-size: 2rem;
    font-weight: 600;
    line-height: 1;
}
.metric-sub {
    font-size: 0.78rem;
    opacity: 0.5;
    margin-top: 0.25rem;
}

/* Section headers */
.section-title {
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    opacity: 0.45;
    font-family: 'DM Mono', monospace;
    margin-bottom: 1rem;
    margin-top: 1.5rem;
}

/* Tag badge */
.tag {
    display: inline-block;
    font-size: 0.68rem;
    font-family: 'DM Mono', monospace;
    letter-spacing: 0.08em;
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    margin-right: 0.3rem;
}
.tag-green  { background: rgba(34,197,94,0.12);  color: #22c55e; }
.tag-blue   { background: rgba(59,130,246,0.12); color: #3b82f6; }
.tag-orange { background: rgba(249,115,22,0.12); color: #f97316; }
.tag-red    { background: rgba(239,68,68,0.12);  color: #ef4444; }

/* Divider */
hr { opacity: 0.12; margin: 1.5rem 0; }

/* Code-like mono text */
.mono { font-family: 'DM Mono', monospace; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
FEATURES = ['season','yr','mnth','hr','holiday','weekday',
            'workingday','weathersit','temp','atemp','hum','windspeed']

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

def feature_label(col):
    labels = {
        'season': 'Season', 'yr': 'Year', 'mnth': 'Month', 'hr': 'Hour',
        'holiday': 'Holiday', 'weekday': 'Weekday', 'workingday': 'Working Day',
        'weathersit': 'Weather', 'temp': 'Temp (norm)',
        'atemp': 'Feels-like Temp', 'hum': 'Humidity', 'windspeed': 'Wind Speed'
    }
    return labels.get(col, col)

def metric_card(label, value, sub=""):
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
      {"<div class='metric-sub'>" + sub + "</div>" if sub else ""}
    </div>""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚲 Bike Demand ML")
    st.markdown("<hr>", unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload `hour.csv`", type="csv")

    st.markdown("<div class='section-title'>Model</div>", unsafe_allow_html=True)
    model_choice = st.selectbox(
        "Algorithm",
        ["Decision Tree (Regression)", "Linear Regression",
         "Decision Tree (Classifier — original)", "Logistic Regression (original)"],
        label_visibility="collapsed"
    )

    st.markdown("<div class='section-title'>Split</div>", unsafe_allow_html=True)
    test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    random_state = st.number_input("Random state", value=42, step=1)

    if model_choice.startswith("Decision Tree"):
        st.markdown("<div class='section-title'>Tree Params</div>", unsafe_allow_html=True)
        max_depth = st.slider("Max depth", 2, 30, 10)
        min_samples = st.slider("Min samples split", 2, 50, 2)
    else:
        max_depth, min_samples = 10, 2

    run = st.button("▶  Run Model", use_container_width=True, type="primary")


# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("# Bike Sharing — Demand Prediction")
st.markdown(
    '<span class="tag tag-blue">UCI Bike Sharing Dataset</span>'
    '<span class="tag tag-green">Hourly Data</span>'
    '<span class="tag tag-orange">17,379 rows · 17 cols</span>',
    unsafe_allow_html=True
)
st.markdown("<hr>", unsafe_allow_html=True)

if uploaded is None:
    st.info("Upload `hour.csv` in the sidebar to get started.")
    st.markdown("""
    **Expected columns:** `instant`, `dteday`, `season`, `yr`, `mnth`, `hr`,
    `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`,
    `hum`, `windspeed`, `casual`, `registered`, `cnt`
    """)
    st.stop()

# ── Load & preview ────────────────────────────────────────────────────────────
data = load_data(uploaded)

tab1, tab2, tab3 = st.tabs(["📊  Results", "🗃  Data", "ℹ️  About"])

with tab2:
    st.markdown("<div class='section-title'>Dataset Preview</div>", unsafe_allow_html=True)
    st.dataframe(data.head(20), use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Rows", f"{data.shape[0]:,}")
    with c2: metric_card("Columns", str(data.shape[1]))
    with c3: metric_card("Features used", str(len(FEATURES)))
    with c4: metric_card("Target", "cnt")

    st.markdown("<div class='section-title'>Target Distribution</div>", unsafe_allow_html=True)
    st.bar_chart(data['cnt'].value_counts().sort_index(), height=180)

with tab3:
    st.markdown("""
    ### About This App

    This app trains ML models on the **UCI Bike Sharing Dataset** (hourly records)
    to predict `cnt` — total bike rentals per hour.

    **Features used**
    """)
    for f in FEATURES:
        st.markdown(f"- `{f}` — {feature_label(f)}")
    st.markdown("""
    ---
    **Model notes**

    - **Decision Tree / Linear Regression** treat `cnt` as a *continuous* target
      (regression). These are the correct approaches for this problem.
    - **Decision Tree Classifier / Logistic Regression** replicate the original
      notebook's setup. They work poorly here because `cnt` has ~900 unique values,
      making it an extremely high-cardinality classification problem.
    """)

with tab1:
    if not run:
        st.markdown(
            "<br><br><div style='text-align:center; opacity:0.4;'>"
            "Configure a model in the sidebar and click <b>▶ Run Model</b>"
            "</div>",
            unsafe_allow_html=True
        )
        st.stop()

    # ── Prepare data ──────────────────────────────────────────────────────────
    missing = [c for c in FEATURES + ['cnt'] if c not in data.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        st.stop()

    X = data[FEATURES]
    y = data['cnt']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(random_state)
    )

    is_regression = model_choice in [
        "Decision Tree (Regression)", "Linear Regression"
    ]

    # ── Train ─────────────────────────────────────────────────────────────────
    with st.spinner("Training…"):
        if model_choice == "Decision Tree (Regression)":
            model = DecisionTreeRegressor(
                max_depth=max_depth, min_samples_split=min_samples,
                random_state=int(random_state)
            )
        elif model_choice == "Linear Regression":
            model = LinearRegression()
        elif model_choice == "Decision Tree (Classifier — original)":
            model = DecisionTreeClassifier(
                max_depth=max_depth, min_samples_split=min_samples,
                random_state=int(random_state)
            )
        else:
            model = LogisticRegression(max_iter=200, random_state=int(random_state))

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    # ── Metrics ───────────────────────────────────────────────────────────────
    st.markdown("<div class='section-title'>Performance Metrics</div>",
                unsafe_allow_html=True)

    if is_regression:
        mae  = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2   = r2_score(y_test, y_pred)
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("R² Score", f"{r2:.4f}",
                             "1.0 = perfect" if r2 > 0.9 else "")
        with c2: metric_card("MAE", f"{mae:.1f}", "bikes / hour")
        with c3: metric_card("RMSE", f"{rmse:.1f}", "bikes / hour")
        with c4: metric_card("Test rows", f"{len(y_test):,}")
    else:
        acc = accuracy_score(y_test, y_pred)
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Accuracy", f"{acc:.4f}",
                             "⚠️ Low — see About tab" if acc < 0.1 else "")
        with c2: metric_card("Train rows", f"{len(y_train):,}")
        with c3: metric_card("Test rows",  f"{len(y_test):,}")
        with c4: metric_card("Unique classes", str(y.nunique()),
                             "high-cardinality ⚠️")
        st.warning(
            "**Low accuracy expected.** Classifying `cnt` with ~900 unique values "
            "makes classification impractical. Use the *Regression* models for "
            "meaningful results.",
            icon="⚠️"
        )

    # ── Predictions chart ─────────────────────────────────────────────────────
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Actual vs Predicted (first 200 rows)</div>",
                unsafe_allow_html=True)

    n = 200
    chart_df = pd.DataFrame({
        "Actual":    y_test.values[:n],
        "Predicted": y_pred[:n].astype(float)
    })
    st.line_chart(chart_df, height=260)

    # ── Feature importance (tree only) ────────────────────────────────────────
    if hasattr(model, "feature_importances_"):
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Feature Importances</div>",
                    unsafe_allow_html=True)
        imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
        imp_df = imp.reset_index()
        imp_df.columns = ["Feature", "Importance"]
        st.bar_chart(imp_df.set_index("Feature"), height=240)

    # ── Linear coefficients ───────────────────────────────────────────────────
    if model_choice == "Linear Regression":
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Coefficients</div>",
                    unsafe_allow_html=True)
        coef_df = pd.DataFrame({
            "Feature": FEATURES,
            "Coefficient": model.coef_
        }).sort_values("Coefficient", ascending=False)
        st.dataframe(coef_df, use_container_width=True, hide_index=True)

    # ── Sample predictions ────────────────────────────────────────────────────
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Sample Predictions</div>",
                unsafe_allow_html=True)
    sample = X_test.head(10).copy()
    sample["Actual"]    = y_test.values[:10]
    sample["Predicted"] = np.round(y_pred[:10], 1)
    if is_regression:
        sample["Error"] = (sample["Predicted"] - sample["Actual"]).round(1)
    st.dataframe(sample, use_container_width=True)
