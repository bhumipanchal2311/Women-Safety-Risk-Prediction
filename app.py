"""
WOMEN SAFETY RISK PREDICTION - STREAMLIT APPLICATION

Before running:
1. Run ml_project_women.py once to create the model files.
2. Keep the dataset CSV and these .pkl files in the same folder.
3. Install requirements:
   pip install streamlit pandas numpy scikit-learn joblib matplotlib seaborn pydeck
4. Run:
   streamlit run app.py
"""

from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import pydeck as pdk


# ============================================================
# 1. PAGE CONFIGURATION - MUST BE FIRST STREAMLIT COMMAND
# ============================================================

st.set_page_config(
    page_title="Women Safety Risk Prediction",
    page_icon="🛡️",
    layout="wide"
)

DATA_FILE_NAMES = [
    "Woman_Safety_Dataset_Management.csv",
    "Woman_Safety_Dataset_Management(5).csv",
]

REQUIRED_FEATURES = [
    "city", "area", "latitude", "longitude", "crime_type",
    "crime_count", "time_of_day", "lighting_score",
    "police_station_distance_km", "crowd_density",
    "weather_condition", "safety_score"
]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def locate_dataset():
    for file_name in DATA_FILE_NAMES:
        candidate = Path(file_name)
        if candidate.exists():
            return candidate
    matches = sorted(Path(".").glob("Woman_Safety_Dataset_Management*.csv"))
    if matches:
        return matches[0]
    return None


@st.cache_resource
def load_model_files():
    model_path = Path("best_model.pkl")
    columns_path = Path("feature_columns.pkl")
    info_path = Path("model_info.pkl")

    missing = [
        path.name for path in [model_path, columns_path, info_path]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Model files are missing: " + ", ".join(missing) +
            ". Run ml_project_women.py first."
        )

    model = joblib.load(model_path)
    feature_columns = joblib.load(columns_path)
    model_info = joblib.load(info_path)
    return model, feature_columns, model_info


def safe_mode(series, fallback):
    modes = series.dropna().mode()
    return modes.iloc[0] if not modes.empty else fallback


def location_median(location_df, column, whole_df):
    values = location_df[column].dropna()
    if not values.empty:
        return float(values.median())
    return float(whole_df[column].median())


# ============================================================
# 3. LOAD DATA AND MODEL
# ============================================================

data_path = locate_dataset()
if data_path is None:
    st.error(
        "Dataset CSV not found. Keep Woman_Safety_Dataset_Management.csv "
        "in the same folder as app.py."
    )
    st.stop()

try:
    model, feature_columns, model_info = load_model_files()
except Exception as error:
    st.error(str(error))
    st.stop()

try:
    df = pd.read_csv(data_path)
except Exception as error:
    st.error(f"Could not read dataset: {error}")
    st.stop()

missing_features = [col for col in REQUIRED_FEATURES if col not in df.columns]
if missing_features:
    st.error(f"Dataset is missing required columns: {missing_features}")
    st.stop()

for col in [
    "latitude", "longitude", "crime_count", "lighting_score",
    "police_station_distance_km", "crowd_density", "safety_score"
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["city", "area", "crime_type", "risk_level"]).copy()

if df.empty:
    st.error("The dataset has no usable records after basic cleaning.")
    st.stop()


# ============================================================
# 4. HEADER
# ============================================================

st.title("🛡️ Women Safety Risk Prediction System")
st.write(
    "Predict a risk category from the selected location and surrounding "
    "conditions. This is an educational ML project and should not be used "
    "as a substitute for official safety advice or emergency services."
)

with st.expander("About this model"):
    st.write(f"**Selected algorithm:** {model_info.get('best_model_name', 'Not available')}")
    st.write(f"**Training dataset:** {model_info.get('dataset_file', data_path.name)}")
    st.write(
        "**Model approach:** preprocessing and classification are stored "
        "together in one pipeline. The app sends original feature values "
        "to that pipeline; it does not separately encode categories."
    )
    st.write(
        "The raw incident ID and timestamp are not model inputs. The "
        "timestamp was excluded consistently during training and prediction."
    )


# ============================================================
# 5. DATASET SUMMARY
# ============================================================

st.subheader("📊 Dataset Overview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Records", f"{len(df):,}")
m2.metric("Cities", f"{df['city'].nunique():,}")
m3.metric("Areas", f"{df['area'].nunique():,}")
m4.metric("Risk Categories", f"{df['risk_level'].nunique():,}")


# ============================================================
# 6. LOCATION INFORMATION
# ============================================================

st.header("📍 Location Information")
city_col, area_col = st.columns(2)

with city_col:
    city_options = sorted(df["city"].dropna().unique().tolist())
    city = st.selectbox("Select City", city_options)

city_df = df[df["city"] == city].copy()
area_options = sorted(city_df["area"].dropna().unique().tolist())

with area_col:
    area = st.selectbox("Select Area", area_options)

location_subset = city_df[city_df["area"] == area].copy()
if location_subset.empty:
    location_subset = city_df.copy()


# ============================================================
# 7. INCIDENT CONDITIONS
# ============================================================

st.header("🚨 Incident Conditions")
condition_col1, condition_col2 = st.columns(2)

with condition_col1:
    crime_options = sorted(df["crime_type"].dropna().unique().tolist())
    default_crime = safe_mode(location_subset["crime_type"], crime_options[0])
    crime_type = st.selectbox(
        "Select Crime / Incident Type",
        crime_options,
        index=crime_options.index(default_crime)
    )

with condition_col2:
    time_options = sorted(df["time_of_day"].dropna().unique().tolist())
    default_time = safe_mode(location_subset["time_of_day"], time_options[0])
    time_of_day = st.selectbox(
        "Select Time of Day",
        time_options,
        index=time_options.index(default_time)
    )

weather_options = sorted(df["weather_condition"].dropna().unique().tolist())
default_weather = safe_mode(location_subset["weather_condition"], weather_options[0])
weather_condition = st.selectbox(
    "Select Weather Condition",
    weather_options,
    index=weather_options.index(default_weather)
)


# ============================================================
# 8. NUMERICAL SAFETY INFORMATION
# ============================================================

st.header("📈 Safety Information")
st.caption(
    "The initial values are the historical median for the selected area. "
    "You can adjust them before prediction."
)

left, right = st.columns(2)

with left:
    latitude = st.number_input(
        "Latitude",
        value=location_median(location_subset, "latitude", df),
        format="%.6f"
    )
    longitude = st.number_input(
        "Longitude",
        value=location_median(location_subset, "longitude", df),
        format="%.6f"
    )
    crime_count = st.number_input(
        "Crime Count",
        min_value=0,
        max_value=100000,
        value=max(0, int(round(location_median(location_subset, "crime_count", df)))),
        step=1
    )
    lighting_score = st.number_input(
        "Lighting Score (1 to 10)",
        min_value=1.0,
        max_value=10.0,
        value=float(np.clip(location_median(location_subset, "lighting_score", df), 1, 10)),
        step=0.1
    )

with right:
    police_station_distance_km = st.number_input(
        "Police Station Distance (km)",
        min_value=0.0,
        max_value=1000.0,
        value=max(0.0, location_median(location_subset, "police_station_distance_km", df)),
        step=0.1
    )
    crowd_density = st.number_input(
        "Crowd Density",
        min_value=0,
        max_value=1000000,
        value=max(0, int(round(location_median(location_subset, "crowd_density", df)))),
        step=1
    )

# This regression formula was fitted against the uploaded dataset's
# safety_score column (R-squared approximately 0.9635). It is a
# dataset-derived estimate, not a universal safety formula.
safety_score_estimate = (
    0.9540306451619278
    - 0.007350751220123773 * crime_count
    + 0.04362144351836091 * lighting_score
    - 0.058662186751950854 * police_station_distance_km
)
safety_score = float(np.clip(safety_score_estimate, 0.0, 1.0))

st.metric(
    "Estimated Safety Score",
    f"{safety_score:.2f}",
    help=(
        "Estimated from a linear fit to the uploaded dataset using crime "
        "count, lighting score and police-station distance. This is not "
        "a validated real-world safety score."
    )
)


# ============================================================
# 9. BUILD MODEL INPUT - SAME COLUMNS AS TRAINING
# ============================================================

input_data = pd.DataFrame([{
    "city": city,
    "area": area,
    "latitude": latitude,
    "longitude": longitude,
    "crime_type": crime_type,
    "crime_count": crime_count,
    "time_of_day": time_of_day,
    "lighting_score": lighting_score,
    "police_station_distance_km": police_station_distance_km,
    "crowd_density": crowd_density,
    "weather_condition": weather_condition,
    "safety_score": safety_score
}])

# Strict feature check: do not silently fill missing model inputs with zero.
if set(input_data.columns) != set(feature_columns):
    st.error(
        "The app input features do not match the model's training features. "
        "Please rerun ml_project_women.py using this dataset, then restart the app."
    )
    st.write("Model features:", feature_columns)
    st.write("App features:", input_data.columns.tolist())
    st.stop()

input_data = input_data[feature_columns]


# ============================================================
# 10. PREDICTION
# ============================================================

st.write("")
if st.button("🔮 PREDICT RISK LEVEL", type="primary", use_container_width=True):
    try:
        predicted_label = str(model.predict(input_data)[0])

        st.subheader("🎯 Prediction Result")
        st.success(f"Predicted Risk Level: **{predicted_label}**")

        # Probability output is supported by all five configured models.
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            classifier = model.named_steps["classifier"]
            classes = classifier.classes_

            probability_df = pd.DataFrame({
                "Risk Level": classes,
                "Probability (%)": np.round(probabilities * 100, 2)
            }).sort_values("Probability (%)", ascending=False)

            st.subheader("📊 Risk Probability")
            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )
            st.bar_chart(
                probability_df.set_index("Risk Level"),
                y="Probability (%)"
            )
        else:
            st.info("This model does not provide probability estimates.")

        # Historical crime type distribution for the selected location.
        st.subheader(f"📌 Historical Crime Type Breakdown — {area}, {city}")
        if not location_subset.empty:
            crime_share = (
                location_subset["crime_type"]
                .value_counts(normalize=True)
                .mul(100)
                .round(1)
            )
            chart_df = crime_share.rename_axis("Crime Type").reset_index(name="Share (%)")
            st.bar_chart(chart_df.set_index("Crime Type"))
            st.dataframe(chart_df, use_container_width=True, hide_index=True)
        else:
            st.info("No historical records are available for this location.")

    except Exception as error:
        st.error(f"Prediction failed: {error}")


# ============================================================
# 11. RISK DISTRIBUTION / EXPLORATORY CHARTS
# ============================================================

with st.expander("Explore dataset charts"):
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.write("**Risk Level Distribution**")
        risk_counts = df["risk_level"].value_counts()
        st.bar_chart(risk_counts)

    with chart_col2:
        st.write("**Records by Time of Day**")
        time_counts = df["time_of_day"].value_counts()
        st.bar_chart(time_counts)

    st.write("**Average Safety Score by Risk Level**")
    average_score = df.groupby("risk_level")["safety_score"].mean().sort_values()
    st.bar_chart(average_score)


# ============================================================
# 12. CRIME RISK HEATMAP
# ============================================================

st.header("🗺️ Recorded Incident Heatmap")
st.caption(
    "This map displays recorded dataset points weighted by crime count. "
    "It is a visualization of the supplied data, not a live crime map."
)

map_scope = st.radio(
    "Map Scope",
    ["All India", "Selected City"],
    horizontal=True
)

if map_scope == "Selected City":
    map_df = city_df[["latitude", "longitude", "crime_count"]].dropna().copy()
    zoom_level = 9
else:
    map_df = df[["latitude", "longitude", "crime_count"]].dropna().copy()
    zoom_level = 4

if not map_df.empty:
    heatmap_layer = pdk.Layer(
        "HeatmapLayer",
        data=map_df,
        get_position="[longitude, latitude]",
        get_weight="crime_count",
        radiusPixels=55,
        aggregation="MEAN"
    )

    view_state = pdk.ViewState(
        latitude=float(map_df["latitude"].mean()),
        longitude=float(map_df["longitude"].mean()),
        zoom=zoom_level,
        pitch=0
    )

    st.pydeck_chart(
        pdk.Deck(
            layers=[heatmap_layer],
            initial_view_state=view_state,
            map_style=None
        ),
        use_container_width=True
    )
else:
    st.info("No valid latitude/longitude records are available to display.")


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()
st.caption(
    "Women Safety Risk Prediction | Machine Learning Classification Project"
)
