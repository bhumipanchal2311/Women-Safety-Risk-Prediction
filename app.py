"""
WOMEN SAFETY RISK PREDICTION - STREAMLIT APP (PROFESSIONAL SLATE BLUE THEME)
Run: streamlit run app_corrected.py

Required files in the same folder:
- best_model.pkl
- feature_columns.pkl
- model_info.pkl
- Woman_Safety_Dataset_Management.csv (or matching dataset filename)

Install:
pip install streamlit pandas numpy scikit-learn joblib pydeck
"""

from pathlib import Path
from datetime import datetime
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
import pydeck as pdk


# ------------------------- PAGE CONFIG -------------------------
st.set_page_config(
    page_title="Women Safety | Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- PROFESSIONAL SLATE BLUE THEME -------------------------
st.markdown(
    """
    <style>
    :root {
        --navy: #243B53;
        --blue: #2563EB;
        --blue-hover: #1D4ED8;
        --page: #F4F7FB;
        --surface: #FFFFFF;
        --ink: #1E293B;
        --muted: #64748B;
        --border: #CBD5E1;
    }

    /* Main application surface */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMain"] > div {
        background: var(--page) !important;
        color: var(--ink) !important;
    }

    /* All normal text, labels and captions in main page */
    [data-testid="stMain"] p,
    [data-testid="stMain"] span,
    [data-testid="stMain"] label,
    [data-testid="stMain"] [data-testid="stWidgetLabel"],
    [data-testid="stMain"] [data-testid="stWidgetLabel"] *,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"],
    [data-testid="stMain"] [data-testid="stCaptionContainer"],
    [data-testid="stMain"] .stCaption {
        color: var(--ink) !important;
        opacity: 1 !important;
    }

    /* Make widget titles visibly dark and bold */
    [data-testid="stMain"] [data-testid="stWidgetLabel"] *,
    [data-testid="stMain"] .stSelectbox label,
    [data-testid="stMain"] .stNumberInput label,
    [data-testid="stMain"] .stTextInput label,
    [data-testid="stMain"] .stMultiSelect label {
        color: var(--navy) !important;
        -webkit-text-fill-color: var(--navy) !important;
        font-weight: 650 !important;
        opacity: 1 !important;
    }

    /* Headings */
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4,
    [data-testid="stMain"] h5,
    [data-testid="stMain"] h6 {
        color: var(--navy) !important;
        -webkit-text-fill-color: var(--navy) !important;
        font-weight: 750 !important;
    }

    /* Select boxes: outer control, selected value and dropdown arrow */
    [data-testid="stMain"] [data-baseweb="select"] > div,
    [data-testid="stMain"] [data-baseweb="select"] > div > div {
        background-color: #FFFFFF !important;
        border-color: var(--border) !important;
    }
    [data-testid="stMain"] [data-baseweb="select"] *,
    [data-testid="stMain"] [data-baseweb="select"] input {
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
        opacity: 1 !important;
    }

    /* Number, text and date inputs */
    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea,
    [data-testid="stMain"] [data-baseweb="input"] > div,
    [data-testid="stMain"] [data-baseweb="base-input"] {
        background-color: #FFFFFF !important;
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
        border-color: var(--border) !important;
        opacity: 1 !important;
    }

    /* Number input +/- controls */
    [data-testid="stMain"] [data-testid="stNumberInput"] button {
        background: #FFFFFF !important;
        color: var(--navy) !important;
        border-color: var(--border) !important;
    }
    [data-testid="stMain"] [data-testid="stNumberInput"] button svg {
        fill: var(--navy) !important;
        color: var(--navy) !important;
    }

    /* Dropdown popup options */
    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"],
    [role="option"] {
        background: #FFFFFF !important;
        color: var(--ink) !important;
    }
    [data-baseweb="popover"] *,
    [data-baseweb="menu"] *,
    [role="option"] * {
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
    }

    /* Sidebar retains navy background and white text */
    [data-testid="stSidebar"] {
        background: linear-gradient(165deg, #243B53 0%, #304D6A 100%) !important;
        border-right: 1px solid rgba(255,255,255,.12);
    }
    [data-testid="stSidebar"] *,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        color: #F8FAFC !important;
        -webkit-text-fill-color: #F8FAFC !important;
    }

    /* App title */
    .main-title {
        font-size: 2.15rem;
        font-weight: 800;
        color: var(--navy) !important;
        margin-bottom: .15rem;
    }
    .sub-title {
        color: var(--muted) !important;
        margin-bottom: 1.2rem;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid #E1E7EE !important;
        border-top: 3px solid #3B82F6 !important;
        padding: 16px 18px;
        border-radius: 13px;
        box-shadow: 0 3px 12px rgba(36,54,75,.045);
    }
    [data-testid="stMetric"] label,
    [data-testid="stMetric"] [data-testid="stMetricLabel"],
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: var(--navy) !important;
        -webkit-text-fill-color: var(--navy) !important;
    }

    /* Buttons */
    [data-testid="stMain"] .stButton button,
    [data-testid="stMain"] [data-testid="stDownloadButton"] button {
        background: var(--blue) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--blue) !important;
        border-radius: 9px !important;
        font-weight: 650 !important;
    }
    [data-testid="stMain"] .stButton button *,
    [data-testid="stMain"] [data-testid="stDownloadButton"] button * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    [data-testid="stMain"] .stButton button:hover,
    [data-testid="stMain"] [data-testid="stDownloadButton"] button:hover {
        background: var(--blue-hover) !important;
    }

    /* Tabs */
    [data-testid="stMain"] [data-testid="stTabs"] button {
        color: var(--ink) !important;
    }
    [data-testid="stMain"] [data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--blue) !important;
        border-bottom-color: var(--blue) !important;
    }

    /* Tables and chart surfaces */
    [data-testid="stMain"] [data-testid="stDataFrame"],
    [data-testid="stMain"] [data-testid="stTable"],
    [data-testid="stMain"] [data-testid="stVegaLiteChart"],
    [data-testid="stMain"] [data-testid="stArrowVegaLiteChart"],
    [data-testid="stMain"] [data-testid="stPyplot"] {
        background: #FFFFFF !important;
        border-radius: 12px;
    }

    [data-testid="stMain"] [data-testid="stVegaLiteChart"] svg text,
    [data-testid="stMain"] [data-testid="stArrowVegaLiteChart"] svg text {
        fill: var(--ink) !important;
    }

    /* Alert messages: force readable light surfaces and dark text.
       Covers st.info, st.warning, st.error and st.success. */
    [data-testid="stMain"] [data-testid="stAlert"],
    [data-testid="stMain"] .stAlert {
        background: #EAF2FF !important;
        border: 1px solid #B8D1F5 !important;
        border-left: 5px solid #2563EB !important;
        border-radius: 10px !important;
        color: #1E293B !important;
        opacity: 1 !important;
    }

    [data-testid="stMain"] [data-testid="stAlert"] *,
    [data-testid="stMain"] .stAlert *,
    [data-testid="stMain"] .stAlert p,
    [data-testid="stMain"] .stAlert span,
    [data-testid="stMain"] .stAlert div {
        color: #1E293B !important;
        -webkit-text-fill-color: #1E293B !important;
        opacity: 1 !important;
    }

    /* Give each alert type a subtle, distinct light background. */
    [data-testid="stMain"] [data-testid="stAlert"][kind="info"],
    [data-testid="stMain"] .stAlert:has([data-testid="stAlertIcon"]) {
        background-color: #EAF2FF !important;
    }

    [data-testid="stMain"] [data-testid="stAlert"] svg,
    [data-testid="stMain"] .stAlert svg {
        fill: currentColor !important;
        opacity: 1 !important;
    }


    /* Keep chart containers light even when the browser or Streamlit uses dark mode. */
    [data-testid="stMain"] [data-testid="stVegaLiteChart"],
    [data-testid="stMain"] [data-testid="stArrowVegaLiteChart"],
    [data-testid="stMain"] .vega-embed,
    [data-testid="stMain"] .vega-embed details {
        background-color: #FFFFFF !important;
        color: #1E293B !important;
    }

    [data-testid="stMain"] [data-testid="stDataFrame"],
    [data-testid="stMain"] [data-testid="stTable"] {
        color-scheme: light !important;
    }

    [data-testid="stMain"] [data-testid="stDataFrame"] *,
    [data-testid="stMain"] [data-testid="stTable"] * {
        color-scheme: light !important;
    }

    hr { border-color: #E1E7EE !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------- CONSTANTS -------------------------
DATA_FILE_NAMES = [
    "Woman_Safety_Dataset_Management.csv",
    "Woman_Safety_Dataset_Management(5).csv",
]
REQUIRED_FEATURES = [
    "city", "area", "latitude", "longitude", "crime_type",
    "crime_count", "time_of_day", "lighting_score",
    "police_station_distance_km", "crowd_density",
    "weather_condition", "safety_score",
]
NUMERIC_COLUMNS = [
    "latitude", "longitude", "crime_count", "lighting_score",
    "police_station_distance_km", "crowd_density", "safety_score",
]
WIDGET_KEYS = [
    "form_city", "form_area", "form_crime", "form_time", "form_weather",
    "form_latitude", "form_longitude", "form_crime_count",
    "form_lighting", "form_police_distance", "form_crowd",
]


# ------------------------- HELPERS -------------------------
def locate_dataset():
    for name in DATA_FILE_NAMES:
        path = Path(name)
        if path.exists():
            return path
    matches = sorted(Path(".").glob("Woman_Safety_Dataset_Management*.csv"))
    return matches[0] if matches else None


@st.cache_resource
def load_model_files():
    paths = {
        "model": Path("best_model.pkl"),
        "columns": Path("feature_columns.pkl"),
        "info": Path("model_info.pkl"),
    }
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s): " + ", ".join(missing)
            + ". Run your training script first."
        )
    model = joblib.load(paths["model"])
    columns = joblib.load(paths["columns"])
    info = joblib.load(paths["info"])
    return model, list(columns), info


def safe_mode(series, fallback):
    values = series.dropna().mode()
    return values.iloc[0] if not values.empty else fallback


def median_value(area_df, full_df, column, fallback=0.0):
    vals = area_df[column].dropna()
    if vals.empty:
        vals = full_df[column].dropna()
    return float(vals.median()) if not vals.empty else float(fallback)


def clean_label(value):
    return str(value).replace("_", " ").title()



def show_notice(message, kind="info"):
    """Render a high-contrast notice independent of Streamlit's alert theme."""
    styles = {
        "info":    ("#EAF2FF", "#173B66", "#2563EB"),
        "warning": ("#FFF7E6", "#663C00", "#D97706"),
        "error":   ("#FDECEC", "#7F1D1D", "#DC2626"),
        "success": ("#EAF7EE", "#14532D", "#16A34A"),
    }
    background, foreground, accent = styles.get(kind, styles["info"])
    safe_message = html.escape(str(message))
    st.markdown(
        f"""
        <div style="
            display:block !important;
            width:100% !important;
            box-sizing:border-box !important;
            padding:16px 20px !important;
            margin:10px 0 16px 0 !important;
            background-color:{background} !important;
            color:{foreground} !important;
            border:1px solid {accent} !important;
            border-left:6px solid {accent} !important;
            border-radius:10px !important;
            opacity:1 !important;
            visibility:visible !important;
            ">
            <p style="
                margin:0 !important;
                padding:0 !important;
                background:transparent !important;
                color:{foreground} !important;
                -webkit-text-fill-color:{foreground} !important;
                font-size:16px !important;
                font-weight:600 !important;
                line-height:1.55 !important;
                opacity:1 !important;
                visibility:visible !important;
                ">{safe_message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )




def show_bar_chart(data):
    """Render a readable bar chart from either a pandas Series or DataFrame."""
    if isinstance(data, pd.Series):
        chart_data = data.rename_axis("Category").reset_index()
        chart_data.columns = ["Category", "Value"]
    elif isinstance(data, pd.DataFrame):
        # Convert each numeric column into a separate chart series.
        frame = data.copy()
        frame.index.name = "Category"
        chart_data = (
            frame.reset_index()
            .melt(id_vars="Category", var_name="Series", value_name="Value")
        )
        if chart_data["Series"].nunique() == 1:
            chart_data = chart_data[["Category", "Value"]]
        else:
            chart_data["Category"] = (
                chart_data["Category"].astype(str)
                + " — "
                + chart_data["Series"].astype(str)
            )
            chart_data = chart_data[["Category", "Value"]]
    else:
        chart_data = pd.DataFrame(data, columns=["Category", "Value"])

    chart_data["Category"] = chart_data["Category"].astype(str)
    chart_data["Value"] = pd.to_numeric(chart_data["Value"], errors="coerce")
    chart_data = chart_data.dropna(subset=["Value"])

    chart = (
        alt.Chart(chart_data)
        .mark_bar(color="#60A5FA", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "Category:N",
                sort="-y",
                axis=alt.Axis(
                    title=None,
                    labelAngle=-35,
                    labelColor="#1E293B",
                    titleColor="#1E293B",
                    labelFontSize=12,
                    labelLimit=220,
                    domainColor="#94A3B8",
                    tickColor="#94A3B8",
                ),
            ),
            y=alt.Y(
                "Value:Q",
                axis=alt.Axis(
                    title=None,
                    labelColor="#1E293B",
                    titleColor="#1E293B",
                    labelFontSize=12,
                    grid=True,
                    gridColor="#E2E8F0",
                    domainColor="#94A3B8",
                    tickColor="#94A3B8",
                ),
            ),
            tooltip=[
                alt.Tooltip("Category:N", title="Category"),
                alt.Tooltip("Value:Q", title="Count", format=",.2f"),
            ],
        )
        .properties(
            background="#FFFFFF",
            height=320,
            padding={"left": 12, "right": 12, "top": 12, "bottom": 12},
        )
        .configure_view(fill="#FFFFFF", stroke="#CBD5E1")
        .configure_axis(
            labelColor="#1E293B",
            titleColor="#1E293B",
            gridColor="#E2E8F0",
        )
    )
    st.altair_chart(chart, use_container_width=True)


def reset_prediction_form():
    for key in WIDGET_KEYS:
        st.session_state.pop(key, None)
    st.session_state.pop("latest_prediction", None)


def get_model_classes(model):
    if hasattr(model, "classes_"):
        return list(model.classes_)
    if hasattr(model, "named_steps"):
        for step in reversed(list(model.named_steps.values())):
            if hasattr(step, "classes_"):
                return list(step.classes_)
    return []


def safe_model_metrics(info):
    """Normalize saved metric names from train.py for dashboard display."""
    if not isinstance(info, dict):
        return {}

    # The training script saves test metrics with these exact key names.
    metric_key_map = {
        "accuracy": ("test_accuracy", "accuracy"),
        "precision": ("test_precision_weighted", "precision", "precision_weighted"),
        "recall": ("test_recall_weighted", "recall", "recall_weighted"),
        "f1_score": ("test_f1_weighted", "f1_score", "f1", "f1_weighted"),
        "r2": ("r2",),
        "mae": ("mae",),
        "mse": ("mse",),
        "rmse": ("rmse",),
    }
    metrics = {}
    for display_name, possible_keys in metric_key_map.items():
        for key in possible_keys:
            value = info.get(key)
            if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(float(value)):
                metrics[display_name] = float(value)
                break
    return metrics


def make_report(prediction):
    report_df = pd.DataFrame([{
        "Prediction Date": prediction["timestamp"],
        "City": prediction["city"],
        "Area": prediction["area"],
        "Crime Type": prediction["crime_type"],
        "Time of Day": prediction["time_of_day"],
        "Weather": prediction["weather_condition"],
        "Crime Count": prediction["crime_count"],
        "Lighting Score": prediction["lighting_score"],
        "Police Station Distance (km)": prediction["police_station_distance_km"],
        "Crowd Density": prediction["crowd_density"],
        "Estimated Safety Score": prediction["safety_score"],
        "Predicted Risk Level": prediction["risk"],
        "Top Probability (%)": prediction.get("top_probability", np.nan),
    }])
    return report_df


# ------------------------- LOAD DATA AND MODEL -------------------------
data_path = locate_dataset()
if data_path is None:
    st.error(
        "Dataset CSV not found. Put Woman_Safety_Dataset_Management.csv "
        "in the same folder as app.py."
    )
    st.stop()

try:
    model, feature_columns, model_info = load_model_files()
except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.stop()

try:
    df = pd.read_csv(data_path)
except Exception as exc:
    st.error(f"Could not read dataset: {exc}")
    st.stop()

required_data_columns = REQUIRED_FEATURES + ["risk_level"]
missing = [col for col in required_data_columns if col not in df.columns]
if missing:
    st.error(f"Dataset is missing required column(s): {', '.join(missing)}")
    st.stop()

for col in NUMERIC_COLUMNS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["city", "area", "crime_type", "risk_level"]).copy()
if df.empty:
    st.error("No usable dataset records were found after basic cleaning.")
    st.stop()

# Normalize text values to prevent blank dropdown options.
for col in ["city", "area", "crime_type", "time_of_day", "weather_condition", "risk_level"]:
    df[col] = df[col].astype(str).str.strip()
    df = df[df[col].ne("") & df[col].ne("nan")]

if df.empty:
    st.error("The dataset contains no usable records.")
    st.stop()


# ------------------------- SIDEBAR NAVIGATION -------------------------
with st.sidebar:
    st.markdown("## 🛡️ Women Safety")
    st.caption("Risk Intelligence System")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["🏠 Dashboard", "🔮 Risk Prediction", "📊 Data Analysis", "🗺️ Crime Map"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.caption(f"Dataset: {data_path.name}")
    st.caption("Educational project • Not an emergency service")


# ------------------------- HEADER -------------------------
st.markdown('<div class="main-title">Women Safety Risk Prediction</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Explore recorded incident patterns and estimate a risk category from selected conditions.</div>',
    unsafe_allow_html=True,
)
show_notice(
    "This project uses the supplied dataset and a trained machine-learning model. "
    "It is not a live crime-monitoring system and must not replace official safety "
    "information or emergency services.",
    "info",
)


# ========================= DASHBOARD =========================
if page == "🏠 Dashboard":
    st.markdown("### 📌 Dataset at a glance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Cities", f"{df['city'].nunique():,}")
    c3.metric("Areas", f"{df['area'].nunique():,}")
    c4.metric("Risk Categories", f"{df['risk_level'].nunique():,}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Risk category distribution")
        risk_counts = df["risk_level"].value_counts().rename_axis("Risk Level")
        show_bar_chart(risk_counts)
    with right:
        st.markdown("#### Top 5 areas by recorded crime count")
        top_areas = (
            df.groupby(["city", "area"], as_index=False)["crime_count"]
            .sum(min_count=1)
            .dropna()
            .nlargest(5, "crime_count")
        )
        if not top_areas.empty:
            top_areas["Location"] = top_areas["area"] + " (" + top_areas["city"] + ")"
            show_bar_chart(top_areas.set_index("Location")["crime_count"])
        else:
            st.caption("Crime-count values are unavailable.")

    st.markdown("#### Average safety score by risk level")
    avg_score = df.groupby("risk_level")["safety_score"].mean().dropna().sort_values()
    if not avg_score.empty:
        show_bar_chart(avg_score)
    else:
        st.caption("Safety-score values are unavailable.")

    st.caption("Counts and averages describe the uploaded dataset, not current real-world conditions.")


# ========================= RISK PREDICTION =========================
elif page == "🔮 Risk Prediction":
    st.markdown("### 🔮 Enter conditions for prediction")
    st.caption("Default numerical values are based on the selected area's historical median.")

    st.button("↺ Reset form", on_click=reset_prediction_form, type="secondary")

    city_options = sorted(df["city"].unique().tolist())
    city = st.selectbox("City", city_options, key="form_city")
    city_df = df[df["city"] == city].copy()

    area_options = sorted(city_df["area"].unique().tolist())
    area = st.selectbox("Area", area_options, key="form_area")
    area_df = city_df[city_df["area"] == area].copy()
    if area_df.empty:
        area_df = city_df

    col1, col2 = st.columns(2)
    with col1:
        crime_options = sorted(df["crime_type"].unique().tolist())
        crime_default = safe_mode(area_df["crime_type"], crime_options[0])
        crime_type = st.selectbox(
            "Crime / incident type", crime_options,
            index=crime_options.index(crime_default), key="form_crime"
        )
        time_options = sorted(df["time_of_day"].unique().tolist())
        time_default = safe_mode(area_df["time_of_day"], time_options[0])
        time_of_day = st.selectbox(
            "Time of day", time_options,
            index=time_options.index(time_default), key="form_time"
        )
        weather_options = sorted(df["weather_condition"].unique().tolist())
        weather_default = safe_mode(area_df["weather_condition"], weather_options[0])
        weather = st.selectbox(
            "Weather condition", weather_options,
            index=weather_options.index(weather_default), key="form_weather"
        )

    with col2:
        latitude = median_value(area_df, df, "latitude")
        longitude = median_value(area_df, df, "longitude")
        
        crime_count = st.number_input(
            "Crime count", min_value=0, max_value=100000,
            value=max(0, int(round(median_value(area_df, df, "crime_count")))),
            step=1, key="form_crime_count"
        )
        lighting = st.number_input(
            "Lighting score (1–10)", min_value=1.0, max_value=10.0,
            value=float(np.clip(median_value(area_df, df, "lighting_score", 5), 1, 10)),
            step=0.1, key="form_lighting"
        )
        police_distance = st.number_input(
            "Police station distance (km)", min_value=0.0, max_value=1000.0,
            value=max(0.0, median_value(area_df, df, "police_station_distance_km")),
            step=0.1, key="form_police_distance"
        )
        crowd = st.number_input(
            "Crowd density", min_value=0, max_value=1000000,
            value=max(0, int(round(median_value(area_df, df, "crowd_density")))),
            step=1, key="form_crowd"
        )

    # Retain the same dataset-derived formula used in the supplied app.
    # It is an estimate, not a validated universal safety equation.
    estimated_safety_score = float(np.clip(
        0.9540306451619278
        - 0.007350751220123773 * crime_count
        + 0.04362144351836091 * lighting
        - 0.058662186751950854 * police_distance,
        0.0, 1.0
    ))
    st.metric(
        "Estimated Safety Score", f"{estimated_safety_score:.2f}",
        help="Dataset-derived estimate from crime count, lighting and police-station distance; not a validated real-world safety score."
    )

    if st.button("🔮 Predict Risk Level", type="primary", use_container_width=True):
        input_row = pd.DataFrame([{
            "city": city,
            "area": area,
            "latitude": latitude,
            "longitude": longitude,
            "crime_type": crime_type,
            "crime_count": crime_count,
            "time_of_day": time_of_day,
            "lighting_score": lighting,
            "police_station_distance_km": police_distance,
            "crowd_density": crowd,
            "weather_condition": weather,
        }])

        if set(input_row.columns) != set(feature_columns):
            st.error(
                "The app's prediction columns do not match the saved model's training columns. "
                "Please retrain the model and regenerate feature_columns.pkl."
            )
            st.write("Expected by model:", feature_columns)
            st.write("Provided by app:", input_row.columns.tolist())
        else:
            try:
                input_row = input_row[feature_columns]
                predicted = str(model.predict(input_row)[0])
                top_probability = None
                probabilities = None
                classes = get_model_classes(model)

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(input_row)[0]
                    if not classes:
                        classes = [f"Class {i+1}" for i in range(len(probabilities))]
                    if len(classes) == len(probabilities):
                        prob_df = pd.DataFrame({
                            "Risk Level": [str(x) for x in classes],
                            "Probability (%)": np.asarray(probabilities, dtype=float) * 100,
                        }).sort_values("Probability (%)", ascending=False)
                        top_probability = float(prob_df.iloc[0]["Probability (%)"])
                    else:
                        prob_df = None
                else:
                    prob_df = None

                result = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "city": city,
                    "area": area,
                    "crime_type": crime_type,
                    "time_of_day": time_of_day,
                    "weather_condition": weather,
                    "crime_count": int(crime_count),
                    "lighting_score": float(lighting),
                    "police_station_distance_km": float(police_distance),
                    "crowd_density": int(crowd),
                    "safety_score": estimated_safety_score,
                    "risk": predicted,
                    "top_probability": top_probability,
                }

                st.session_state["latest_prediction"] = result
                if "prediction_history" not in st.session_state:
                    st.session_state["prediction_history"] = []
                st.session_state["prediction_history"].insert(0, result)
                st.session_state["prediction_history"] = st.session_state["prediction_history"][:50]

                st.markdown("### 🎯 Prediction result")
                risk_lower = predicted.lower()
                if "high" in risk_lower or "critical" in risk_lower:
                    show_notice(f"Predicted risk level: {predicted}", "error")
                elif "medium" in risk_lower or "moderate" in risk_lower:
                    show_notice(f"Predicted risk level: {predicted}", "warning")
                else:
                    show_notice(f"Predicted risk level: {predicted}", "success")

                if prob_df is not None:
                    st.markdown("#### Model probability by risk category")
                    st.dataframe(
                        prob_df.style.format({"Probability (%)": "{:.2f}%"}),
                        use_container_width=True, hide_index=True
                    )
                    show_bar_chart(prob_df.set_index("Risk Level")["Probability (%)"])
                else:
                    st.caption("This saved model does not provide class probabilities.")

                historical = (
                    area_df["crime_type"].value_counts()
                    .rename_axis("Crime Type").reset_index(name="Recorded Count")
                )
                st.markdown(f"#### Recorded incident types in {area}, {city}")
                if not historical.empty:
                    show_bar_chart(historical.set_index("Crime Type"))
                    st.dataframe(historical, use_container_width=True, hide_index=True)

            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    # Latest report remains visible after Streamlit reruns.
    latest = st.session_state.get("latest_prediction")
    if latest:
        st.markdown("### 📄 Prediction report")
        st.write(
            f"**{latest['risk']} risk** • {latest['area']}, {latest['city']} "
            f"• {latest['timestamp']}"
        )
        report = make_report(latest)
        st.download_button(
            "⬇️ Download prediction report (CSV)",
            data=report.to_csv(index=False).encode("utf-8-sig"),
            file_name="women_safety_prediction_report.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("### 🕘 Prediction history")
    history = st.session_state.get("prediction_history", [])
    if history:
        history_df = pd.DataFrame(history)
        display_cols = [
            "timestamp", "city", "area", "risk", "crime_type",
            "crime_count", "top_probability",
        ]
        display_cols = [c for c in display_cols if c in history_df.columns]
        st.dataframe(
            history_df[display_cols].rename(columns={
                "timestamp": "Date & Time", "city": "City", "area": "Area",
                "risk": "Predicted Risk", "crime_type": "Incident Type",
                "crime_count": "Crime Count", "top_probability": "Top Probability (%)",
            }),
            use_container_width=True, hide_index=True
        )
        h1, h2 = st.columns(2)
        with h1:
            st.download_button(
                "Download prediction history",
                data=history_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="prediction_history.csv",
                mime="text/csv",
            )
        with h2:
            if st.button("Clear prediction history"):
                st.session_state["prediction_history"] = []
                st.session_state.pop("latest_prediction", None)
                st.rerun()
    else:
        st.caption("No predictions have been made in this session yet.")


# ========================= DATA ANALYSIS =========================
elif page == "📊 Data Analysis":
    st.markdown("### 📊 Explore dataset")
    filter1, filter2, filter3 = st.columns(3)

    with filter1:
        selected_cities = st.multiselect(
            "Filter by city", sorted(df["city"].unique()),
            default=sorted(df["city"].unique())
        )
    filtered = df[df["city"].isin(selected_cities)]

    with filter2:
        selected_risks = st.multiselect(
            "Filter by risk level", sorted(df["risk_level"].unique()),
            default=sorted(df["risk_level"].unique())
        )
    filtered = filtered[filtered["risk_level"].isin(selected_risks)]

    with filter3:
        selected_crimes = st.multiselect(
            "Filter by incident type", sorted(df["crime_type"].unique()),
            default=sorted(df["crime_type"].unique())
        )
    filtered = filtered[filtered["crime_type"].isin(selected_crimes)]

    st.metric("Filtered Records", f"{len(filtered):,}")
    if filtered.empty:
        st.warning("No records match the selected filters. Change the filters to view data.")
    else:
        a, b = st.columns(2)
        with a:
            st.markdown("#### Crime type distribution")
            show_bar_chart(filtered["crime_type"].value_counts())
        with b:
            st.markdown("#### Risk level distribution")
            show_bar_chart(filtered["risk_level"].value_counts())

        st.markdown("#### Top 5 areas by crime count")
        top = (
            filtered.groupby(["city", "area"], as_index=False)["crime_count"]
            .sum(min_count=1).dropna().nlargest(5, "crime_count")
        )
        if not top.empty:
            top["Location"] = top["area"] + " (" + top["city"] + ")"
            show_bar_chart(top.set_index("Location")["crime_count"])

        st.markdown("#### Average safety score by risk level")
        scores = filtered.groupby("risk_level")["safety_score"].mean().dropna()
        if not scores.empty:
            show_bar_chart(scores)

        with st.expander("View filtered dataset"):
            st.dataframe(filtered, use_container_width=True, hide_index=True)
            st.download_button(
                "Download filtered data",
                data=filtered.to_csv(index=False).encode("utf-8-sig"),
                file_name="filtered_women_safety_dataset.csv",
                mime="text/csv",
            )


# ========================= CRIME MAP =========================
elif page == "🗺️ Crime Map":
    st.markdown("### 🗺️ Recorded incident heatmap")
    st.caption("Map points come from the uploaded dataset. This is not a live crime map.")

    map_city = st.selectbox("Select map scope", ["All cities"] + sorted(df["city"].unique()))
    map_data = df if map_city == "All cities" else df[df["city"] == map_city]

    map_df = map_data[["latitude", "longitude", "crime_count"]].dropna().copy()
    map_df = map_df[
        map_df["latitude"].between(-90, 90)
        & map_df["longitude"].between(-180, 180)
    ]

    if map_df.empty:
        st.warning("There are no valid latitude and longitude records for this selection.")
    else:
        center_lat = float(map_df["latitude"].mean())
        center_lon = float(map_df["longitude"].mean())
        zoom = 4 if map_city == "All cities" else 9

        heat_layer = pdk.Layer(
            "HeatmapLayer",
            data=map_df,
            get_position="[longitude, latitude]",
            get_weight="crime_count",
            radiusPixels=55,
            aggregation="MEAN",
        )
        view = pdk.ViewState(
            latitude=center_lat, longitude=center_lon, zoom=zoom, pitch=0
        )
        st.pydeck_chart(
            pdk.Deck(
                layers=[heat_layer],
                initial_view_state=view,
                map_style=None,
                tooltip={"text": "Recorded crime intensity"},
            ),
            use_container_width=True,
        )
        st.caption(f"Mapped records: {len(map_df):,}")


# ========================= MODEL PERFORMANCE =========================
# Performance is included on the Dashboard below charts to avoid a separate
# page; values are shown only if the training script saved them in model_info.pkl.
if page == "🏠 Dashboard":
    st.markdown("---")
    st.markdown("### 🧠 Model information & performance")
    model_name = model_info.get("best_model_name", "Not recorded") if isinstance(model_info, dict) else "Not recorded"
    st.write(f"**Selected algorithm:** {model_name}")

    metrics = safe_model_metrics(model_info)
    metric_values = {
        k: v for k, v in metrics.items()
        if k not in ["best_model_name", "dataset_file", "training_date"]
        and isinstance(v, (int, float, np.integer, np.floating))
        and np.isfinite(float(v))
    }
    if metric_values:
        metric_cols = st.columns(min(4, len(metric_values)))
        for i, (name, value) in enumerate(metric_values.items()):
            metric_cols[i % len(metric_cols)].metric(clean_label(name), f"{float(value):.3f}")
    else:
        show_notice(
            "No numeric evaluation metrics were found in model_info.pkl. "
            "To show accuracy, precision, recall or F1-score, save those values "
            "from the training script into model_info.pkl.",
            "info",
        )

    if isinstance(model_info, dict):
        if model_info.get("dataset_file"):
            st.caption(f"Training dataset recorded in model info: {model_info['dataset_file']}")
        if model_info.get("training_date"):
            st.caption(f"Training date: {model_info['training_date']}")

st.markdown("---")
st.caption(
    "Women Safety Risk Prediction • Machine Learning Classification Project "
    "• Predictions are estimates based on historical dataset patterns."
)
