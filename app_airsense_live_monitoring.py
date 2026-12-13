

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import textwrap
import json
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AirSense AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# 2. HTML RENDERING FUNCTION
# Fixes unwanted HTML code appearing inside cards
# =====================================================


def render_html(content):
    st.html(textwrap.dedent(content).strip())

# =====================================================
# 3. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not os.path.exists("aqi_model.pkl"):
        return None

    with open("aqi_model.pkl", "rb") as file:
        return pickle.load(file)


model = load_model()

# PM2.5 input range requested for the website: 0–300 µg/m³.
# The model's predicted AQI is not clipped; at the upper end it may exceed 500.
MAX_PM25_INPUT = 300.0

# =====================================================
# 4. SESSION STATE
# =====================================================

defaults = {
    "nav_page": "Home",
    "history": [],
    "latest_prediction": None,
    "predicted_category": None,
    "pm25_value": 85.0,
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value

# Keep previously selected values inside the requested PM2.5 input range (0–300).
st.session_state.pm25_value = min(float(st.session_state.pm25_value), MAX_PM25_INPUT)
for _slider_key in ("pm25_slider",):
    if _slider_key in st.session_state:
        st.session_state[_slider_key] = min(float(st.session_state[_slider_key]), MAX_PM25_INPUT)

# =====================================================
# 5. AQI CLASSIFICATION
# =====================================================

def get_category(aqi):

    if aqi < 0 or aqi > 500:
        return "Outside Range"

    elif aqi <= 50:
        return "Good"

    elif aqi <= 100:
        return "Satisfactory"

    elif aqi <= 200:
        return "Moderate"

    elif aqi <= 300:
        return "Poor"

    elif aqi <= 400:
        return "Very Poor"

    else:
        return "Severe"


# =====================================================
# 6. CATEGORY COLOURS AND MESSAGES
# =====================================================

colors = {
    "Good": "#2196F3",
    "Satisfactory": "#84CC16",
    "Moderate": "#808080",
    "Poor": "#F97316",
    "Very Poor": "#DC2626",
    "Severe": "#7F1D1D",
    "Outside Range": "#64748B"
}

messages = {
    "Good": "Good! Well done. The predicted air quality is in the good category.",
    "Satisfactory": "Air quality is acceptable. Sensitive individuals should remain aware.",
    "Moderate": "Sensitive people may experience discomfort.",
    "Poor": "Prolonged outdoor exposure may cause discomfort.",
    "Very Poor": "Reduce prolonged outdoor activities.",
    "Severe": "Avoid strenuous outdoor activities.",
    "Outside Range": "The prediction is outside the standard AQI range of 0–500."
}

# =====================================================
# 7. CATEGORY-BASED SKY AND CLOUD SETTINGS
# =====================================================

scenes = {

    "Good": {
        "sky": "linear-gradient(180deg,#087FC1 0%,#42A9DF 55%,#BCEBFA 100%)",
        "cloud": "#FFFFFF",
        "shadow": "#C6E7F5"
    },

    "Satisfactory": {
        "sky": "linear-gradient(180deg,#548EAF 0%,#9CBFD1 55%,#DCE8EC 100%)",
        "cloud": "#DCEAF0",
        "shadow": "#9CB8C8"
    },

    "Moderate": {
        "sky": "linear-gradient(180deg,#667984 0%,#A5B0B5 55%,#D0D3D3 100%)",
        "cloud": "#ADB7BC",
        "shadow": "#69767D"
    },

    "Poor": {
        "sky": "linear-gradient(180deg,#777C7C 0%,#AAA69D 55%,#C5BCAF 100%)",
        "cloud": "#AAA49A",
        "shadow": "#716D68"
    },

    "Very Poor": {
        "sky": "linear-gradient(180deg,#20262C 0%,#42494E 55%,#666A69 100%)",
        "cloud": "#41474B",
        "shadow": "#191D21"
    },

    "Severe": {
        "sky": "linear-gradient(180deg,#180B12 0%,#50131D 55%,#791D29 100%)",
        "cloud": "#792E38",
        "shadow": "#190A10"
    },

    "Outside Range": {
        "sky": "linear-gradient(180deg,#53616C 0%,#89959A 55%,#B4B9B7 100%)",
        "cloud": "#B5C0C5",
        "shadow": "#68747B"
    }
}

# =====================================================
# 8. SELECT SCENERY ACCORDING TO PREDICTION
# =====================================================


# =====================================================
# 8. FULL WEBSITE BACKGROUND BASED ON AQI CATEGORY
# =====================================================

page_backgrounds = {
    "Good": "linear-gradient(135deg, #B8E5FA, #E8F7FF, #A6D9F2)",
    "Satisfactory": "linear-gradient(135deg, #C9E0E9, #EEF4F2, #B6D0DB)",
    "Moderate": "linear-gradient(135deg, #BFC8CE, #E3E5E5, #AAB5BC)",
    "Poor": "linear-gradient(135deg, #C6B9A9, #E5DCD0, #B4A99D)",
    "Very Poor": "linear-gradient(135deg, #626C73, #A0A4A3, #454F57)",
    "Severe": "linear-gradient(135deg, #451D29, #8C3944, #25151D)",
    "Outside Range": "linear-gradient(135deg, #AAB8C1, #E0E5E8, #84949E)"
}

category = st.session_state.predicted_category

if category is None:
    page_background = "linear-gradient(135deg, #DDF4FF 0%, #E8E7FF 48%, #DDF8EE 100%)"
    sky = "linear-gradient(135deg, #73C9F5, #B8E9FF, #D9F7FF)"
    cloud = "#FFFFFF"
    cloud_shadow = "#8CCDE8"
    scene_label = "AIR QUALITY MONITORING"
else:
    page_background = page_backgrounds[category]
    sky = page_background
    cloud = scenes[category]["cloud"]
    cloud_shadow = scenes[category]["shadow"]
    scene_label = category.upper() + " AIR QUALITY"

st.html(f"""
<style>
.stApp,
[data-testid="stAppViewContainer"] {{
    background: {page_background} !important;
    background-attachment: fixed !important;
}}
</style>
""")


# =====================================================
# 9. CUSTOM CSS - BUTTER YELLOW THEME
# =====================================================


css = """
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp,
[data-testid="stAppViewContainer"] {
    background: PAGE_BACKGROUND !important;
    background-attachment: fixed !important;
    color: #171717;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #D7F3FF 0%, #DDF8EE 100%);
    border-right: 1px solid #8BCDE0;
}

[data-testid="stSidebar"] * {
    color: #171717 !important;
}

h1, h2, h3, h4, p, label {
    color: #171717;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #075985;
    letter-spacing: -1px;
    text-align: center;
}

.subtitle {
    color: #31566B;
    font-size: 15px;
    text-align: center;
}

/* WELCOME CARD */

.welcome-card {
    background: #FFFDF5;
    border: 1px solid #E3D5A9;
    border-radius: 16px;
    padding: 24px;
    line-height: 1.8;
    color: #171717;
    font-size: 15px;
}

/* CATEGORY SCENERY */

.scene {
    height: 190px;
    position: relative;
    overflow: hidden;
    border-radius: 16px;
    margin: 20px 0;
    border: 1px solid rgba(60,50,30,0.15);
    background: SCENE_SKY;
}

.scene-label {
    position: absolute;
    top: 20px;
    left: 25px;
    z-index: 5;
    font-size: 22px;
    font-weight: 800;
    color: white;
    text-shadow: 1px 2px 5px #202020;
}

/* FLOATING CLOUDS */

.cloud {
    position: absolute;
    height: 40px;
    width: 125px;
    border-radius: 50px;
    background: SCENE_CLOUD;
    filter: drop-shadow(0 8px 6px SCENE_SHADOW);
    animation: drift 16s ease-in-out infinite alternate;
}

.cloud:before,
.cloud:after {
    content: "";
    position: absolute;
    background: SCENE_CLOUD;
    border-radius: 50%;
}

.cloud:before {
    width: 60px;
    height: 60px;
    top: -27px;
    left: 20px;
}

.cloud:after {
    width: 72px;
    height: 72px;
    top: -37px;
    right: 15px;
}

.cloud.one {
    top: 90px;
    left: 12%;
}

.cloud.two {
    top: 115px;
    left: 52%;
    transform: scale(.8);
    animation-delay: -5s;
}

.cloud.three {
    top: 50px;
    left: 80%;
    transform: scale(.65);
    animation-delay: -8s;
}

@keyframes drift {
    from { margin-left: -15px; }
    to { margin-left: 25px; }
}

/* NAVY BLUE RESULT CARDS */

.result-card {
    background: linear-gradient(135deg, #075985 0%, #2563A6 55%, #5146A8 100%);
    border: 1px solid #397BA8;
    border-radius: 16px;
    padding: 25px;
    min-height: 145px;
    color: #FFFFFF;
    box-shadow: 0 5px 18px rgba(0,0,0,0.12);
}

.result-label {
    color: #D7E5F2;
    font-size: 13px;
    font-weight: 700;
}

.result-value {
    font-size: 38px;
    font-weight: 800;
    color: #FFFFFF;
}

/* NAVY BLUE METRIC CARDS */

/* Rounded analytics chart container */
[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid rgba(20, 43, 69, 0.18) !important;
    border-radius: 20px !important;
    padding: 14px !important;
    background: rgba(255, 255, 255, 0.82) !important;
    box-shadow: 0 8px 24px rgba(20, 43, 69, 0.08) !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #087E8B 0%, #176B9A 55%, #4257A5 100%);
    border: 1px solid #398FA4;
    border-radius: 14px;
    padding: 16px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #FFFFFF !important;
}

/* BUTTONS */

div.stButton > button {
    background: linear-gradient(90deg, #0EA5A4, #3B82F6);
    color: #FFFFFF;
    border: 1px solid #168AA8;
    border-radius: 10px;
    min-height: 43px;
    font-weight: 700;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #0B8F91, #2563EB);
    color: #FFFFFF;
    border-color: #176B9A;
}

/* SLIDER */

[data-testid="stSlider"] {
    color: #171717;
}

/* DIVIDERS */

hr {
    border-color: #9BCFE0;
}

/* DOWNLOAD BUTTON */

[data-testid="stDownloadButton"] button {
    background: linear-gradient(90deg, #0EA5A4, #3B82F6);
    color: #FFFFFF;
    border: 1px solid #168AA8;
    border-radius: 10px;
}

</style>
"""

css = (
    css
    .replace("PAGE_BACKGROUND", page_background)
    .replace("SCENE_SKY", sky)
    .replace("SCENE_CLOUD", cloud)
    .replace("SCENE_SHADOW", cloud_shadow)
)

st.html(css)


# =====================================================
# 10. SCENERY FUNCTION
# =====================================================

def show_scene():

    render_html(f"""
    <div class="scene">

        <div class="scene-label">
            {scene_label}
        </div>

        <div class="cloud one"></div>
        <div class="cloud two"></div>
        <div class="cloud three"></div>

    </div>
    """)

# =====================================================
# 11. SIDEBAR NAVIGATION - original button-style menu
# =====================================================

st.sidebar.title("AirSense AI")
st.sidebar.caption("Smart Air Quality Prediction")
st.sidebar.markdown("---")

if st.sidebar.button("🏠 Home", use_container_width=True):
    st.session_state.nav_page = "Home"
    st.rerun()

if st.sidebar.button("📊 AQI Dashboard", use_container_width=True):
    st.session_state.nav_page = "Dashboard"
    st.rerun()

if st.sidebar.button("📜 Prediction History", use_container_width=True):
    st.session_state.nav_page = "History"
    st.rerun()

if st.sidebar.button("🌍 Delhi Live Monitoring", use_container_width=True):
    st.session_state.nav_page = "Live Monitoring"
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption("MODEL INFORMATION")
st.sidebar.info("Algorithm: Linear Regression")
st.sidebar.info("Input Feature: PM2.5")

page = st.session_state.nav_page

@st.cache_data(ttl=900, show_spinner=False)
def fetch_delhi_air_quality():
    """Fetch model-based current pollutant estimates for Delhi from Open-Meteo."""
    url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality"
        "?latitude=28.6139&longitude=77.2090"
        "&current=pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone"
        "&timezone=Asia%2FKolkata"
    )
    request = Request(url, headers={"User-Agent": "AirSenseAI-Class12-Project/1.0"})
    with urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


# =====================================================
# 12. HOME PAGE
# =====================================================

if page == "Home":

    render_html("""
<div style="text-align:center; padding:65px 0 24px 0;">
    <div style="font-size:17px; font-weight:700; letter-spacing:4px; color:#087E8B;">
        WELCOME TO
    </div>
    <h1 style="
        color:#075985;
        font-size:54px;
        font-weight:800;
        letter-spacing:-1.5px;
        margin:8px 0 10px 0;
    ">
        AirSense AI
    </h1>
    <p style="color:#31566B; font-size:18px; font-weight:600; margin-bottom:8px;">
        Predict the Air. Protect Your Future.
    </p>
    <p style="color:#31566B; font-size:15px; line-height:1.8; max-width:680px; margin:0 auto;">
        An AI-powered platform to estimate air quality using PM2.5 concentration.<br>
        Explore your predicted AQI and understand what the result means.<br>
        Make informed choices with a clearer picture of the air around you.
    </p>
</div>
""")

    _, home_button_col, _ = st.columns([1, 1.2, 1])
    with home_button_col:
        if st.button("🌿  CALCULATE AQI", use_container_width=True, key="home_calculate_aqi"):
            st.session_state.nav_page = "Dashboard"
            st.rerun()

# =====================================================
# 13. AQI DASHBOARD
# =====================================================

elif page == "Dashboard":

    render_html("""
<div style="text-align:center; padding:20px 0;">

    <h1 style="
        color:#075985;
        font-size:34px;
        font-weight:800;
    ">
        AIR QUALITY DASHBOARD
    </h1>

    <p style="color:#31566B;">
        Predict and analyse air quality using Artificial Intelligence.
    </p>

</div>
    """)

    show_scene()

    if model is None:

        st.error(
            "aqi_model.pkl not found. "
            "Keep it in the same folder as app.py."
        )

    else:

        # ---------------------------------------------
        # AQI PREDICTION INPUT
        # ---------------------------------------------

        st.markdown("## AQI Prediction")

        st.write(
            "Select the PM2.5 concentration using the slider."
        )

        pm25 = st.slider(
            "PM2.5 Concentration (µg/m³)",
            min_value=0.0,
            max_value=float(MAX_PM25_INPUT),
            value=float(min(st.session_state.pm25_value, MAX_PM25_INPUT)),
            step=1.0,
            key="pm25_slider"
        )

        st.session_state.pm25_value = pm25

        st.write(f"Selected value: **{pm25:.1f} µg/m³**")
        st.caption(f"PM2.5 input range: 0–{MAX_PM25_INPUT:.0f} µg/m³. Predicted AQI is the model output and may exceed the official 0–500 CPCB range.")

        if st.button(
            "PREDICT AQI",
            use_container_width=True
        ):

            input_data = pd.DataFrame({
                "PM2.5": [pm25]
            })

            prediction = float(
                model.predict(input_data)[0]
            )

            predicted_category = get_category(prediction)

            result = {
                "PM2.5": pm25,
                "Predicted AQI": prediction,
                "Category": predicted_category
            }

            st.session_state.latest_prediction = result.copy()

            st.session_state.predicted_category = predicted_category

            st.session_state.history.append(result.copy())

            st.rerun()

        # ---------------------------------------------
        # PREDICTION RESULT
        # ---------------------------------------------

        result = st.session_state.latest_prediction

        if result is not None:
            value = float(result["Predicted AQI"])
            cat = result["Category"]
            colour = colors[cat]

            st.markdown("---")
            render_html("""<div style="text-align:center;padding:8px 0 2px;">
                <h2 style="color:#075985;font-weight:800;margin-bottom:4px;">PREDICTION RESULT</h2>
                <p style="color:#31566B;margin-top:0;">Your model's predicted air-quality index</p>
            </div>""")

            # CPCB-style segmented AQI scale with a marker for the predicted value.
            # The segment widths reflect the standard AQI bands: 0-50, 51-100,
            # 101-200, 201-300, 301-400 and 401-500.
            if 0 <= value <= 500:
                marker_percent = value / 500 * 100
                render_html(f"""
                <style>
                .aqi-scale-card {{ max-width:1120px; margin:10px auto 14px; padding:22px 20px 18px;
                    background:#FFFDF5; border:1px solid #D8D2B8; border-radius:18px;
                    box-shadow:0 7px 22px rgba(20,43,69,.08); }}
                .aqi-scale-track {{ position:relative; display:flex; height:15px; width:100%;
                    border-radius:20px; overflow:visible; gap:3px; }}
                .aqi-scale-segment {{ height:15px; }}
                .aqi-scale-segment:first-child {{ border-radius:20px 0 0 20px; }}
                .aqi-scale-segment:last-child {{ border-radius:0 20px 20px 0; }}
                .aqi-scale-marker {{ position:absolute; top:-22px; transform:translateX(-50%);
                    font-size:21px; line-height:1; color:#111827; }}
                .aqi-scale-labels {{ display:flex; margin-top:11px; font-size:10px; color:#263746; }}
                .aqi-scale-labels span {{ text-align:left; }}
                .aqi-scale-number {{ margin-top:17px; color:#172B3A; font-size:16px; }}
                .aqi-scale-progress {{ height:8px; margin:0 auto 18px; max-width:1120px;
                    background:#E7EDF2; border-radius:20px; overflow:hidden; }}
                .aqi-scale-progress-fill {{ height:100%; border-radius:20px;
                    background:{colour}; width:{marker_percent:.2f}%; }}
                </style>
                <div class="aqi-scale-card">
                  <div class="aqi-scale-track">
                    <div class="aqi-scale-segment" style="width:10%;background:#00A65A;"></div>
                    <div class="aqi-scale-segment" style="width:10%;background:#75C928;"></div>
                    <div class="aqi-scale-segment" style="width:20%;background:#FFC400;"></div>
                    <div class="aqi-scale-segment" style="width:20%;background:#FF7900;"></div>
                    <div class="aqi-scale-segment" style="width:20%;background:#F00018;"></div>
                    <div class="aqi-scale-segment" style="width:20%;background:#8D1018;"></div>
                    <div class="aqi-scale-marker" style="left:{marker_percent:.2f}%;">▼</div>
                  </div>
                  <div class="aqi-scale-labels">
                    <span style="width:10%;">Good</span>
                    <span style="width:10%;">Satisfactory</span>
                    <span style="width:20%;">Moderate</span>
                    <span style="width:20%;">Poor</span>
                    <span style="width:20%;">Very Poor</span>
                    <span style="width:20%;text-align:right;">Severe</span>
                  </div>
                  <div class="aqi-scale-number">Predicted AQI: <strong>{value:.1f}</strong></div>
                </div>
                <div class="aqi-scale-progress">
                  <div class="aqi-scale-progress-fill"></div>
                </div>
                """)

            # One centred animated meter, followed by the category and explanation.
            if 0 <= value <= 500:
                gauge_percent = value / 500 * 100
                render_html(f"""
                <style>
                @keyframes gaugeEnter {{
                    0% {{ transform:scale(.72) rotate(-18deg); opacity:.2; }}
                    70% {{ transform:scale(1.04); opacity:1; }}
                    100% {{ transform:scale(1) rotate(0); opacity:1; }}
                }}
                .aqi-meter-wrap {{ display:flex; justify-content:center; align-items:center; width:100%; padding:18px 0 12px; }}
                .aqi-gauge {{ width:230px; height:230px; flex:0 0 230px; border-radius:50%;
                    display:grid; place-items:center;
                    background:conic-gradient({colour} 0% {gauge_percent:.2f}%, #DCE7EF {gauge_percent:.2f}% 100%);
                    animation:gaugeEnter .9s cubic-bezier(.2,.8,.2,1); box-shadow:0 12px 30px rgba(20,43,69,.18); }}
                .aqi-gauge-inner {{ width:184px; height:184px; border-radius:50%; background:#FFFFFF;
                    display:flex; flex-direction:column; align-items:center; justify-content:center; color:#123047;
                    box-shadow:inset 0 0 0 1px #E4EDF3; }}
                .aqi-gauge-value {{ font-size:43px; font-weight:800; line-height:1.1; color:#123047; }}
                .aqi-gauge-label {{ font-size:12px; color:#527083; font-weight:700; letter-spacing:1px; }}
                </style>
                <div class="aqi-meter-wrap"><div class="aqi-gauge"><div class="aqi-gauge-inner">
                    <div class="aqi-gauge-value">{value:.1f}</div>
                    <div class="aqi-gauge-label">PREDICTED AQI</div>
                    <div style="font-size:12px;color:#64748B;margin-top:5px;">out of 500</div>
                </div></div></div>
                """)
            else:
                render_html(f"""
                <div style="text-align:center;padding:32px 12px;">
                  <div style="font-size:42px;font-weight:800;color:{colour};">{value:.1f}</div>
                  <div style="color:#64748B;font-weight:700;">PREDICTED AQI — OUTSIDE STANDARD RANGE</div>
                </div>
                """)

            # Category and its explanation appear directly beneath the meter.
            render_html(f"""
            <div style="max-width:720px;margin:0 auto 18px;background:rgba(255,255,255,.92);
                border:1px solid #D7E5EE;border-left:6px solid {colour};border-radius:18px;
                padding:20px 24px;text-align:center;box-shadow:0 8px 22px rgba(20,43,69,.08);">
                <div style="font-size:24px;font-weight:800;color:{colour};">{cat} Air Quality</div>
                <div style="font-size:15px;color:#29465B;margin-top:8px;">{messages[cat]}</div>
            </div>
            """)
        else:
            st.info("Enter a PM2.5 value and click PREDICT AQI to see your result.")

        # =====================================================
        # ANALYTICS
        # =====================================================

        st.markdown("---")

        render_html("""
        <div style="text-align:center; padding:10px;">
            <h2 style="color:#075985;font-weight:800;">
                AIR QUALITY ANALYTICS
            </h2>
            <p style="color:#31566B;">
                Relationship between PM2.5 concentration and predicted AQI.
            </p>
        </div>
        """)

        graph_category = (
            st.session_state.predicted_category
            if st.session_state.predicted_category is not None
            else "Moderate"
        )
        graph_colour = colors[graph_category]

        # Generate predictions across the full PM2.5 slider range.
        pm_values = np.linspace(0, MAX_PM25_INPUT, 101)
        graph_input = pd.DataFrame({"PM2.5": pm_values})
        graph_predictions = np.asarray(
            model.predict(graph_input), dtype=float
        ).reshape(-1)

        graph_data = pd.DataFrame({
            "PM2.5": pm_values,
            "Predicted AQI": graph_predictions
        }).replace([np.inf, -np.inf], np.nan).dropna()

        graph_data = graph_data.sort_values("PM2.5")

        if graph_data.empty:
            st.warning("The model did not return valid numeric predictions for the graph.")
        else:
            y_min = float(graph_data["Predicted AQI"].min())
            y_max = float(graph_data["Predicted AQI"].max())
            y_span = y_max - y_min
            y_padding = max(y_span * 0.12, 5.0)

            # Use Matplotlib instead of Altair to avoid the browser-side
            # Vega-Lite rendering error shown in the earlier screenshot.
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(11, 4.5), dpi=120)
            fig.patch.set_facecolor("#FFFFFF")
            ax.set_facecolor("#FFFFFF")

            ax.plot(
                graph_data["PM2.5"],
                graph_data["Predicted AQI"],
                color=graph_colour,
                linewidth=3.2,
                marker="o",
                markersize=3.2,
                markevery=5
            )

            ax.set_xlim(0, 500)
            ax.set_ylim(y_min - y_padding, y_max + y_padding)
            ax.set_xlabel("PM2.5 Concentration (µg/m³)", fontsize=11, fontweight="bold")
            ax.set_ylabel("Predicted AQI", fontsize=11, fontweight="bold")
            ax.set_title(
                f"Prediction trend — {graph_category}",
                fontsize=13,
                fontweight="bold",
                color=graph_colour,
                pad=14
            )
            ax.grid(True, linestyle="--", alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#CBD5E1")
            ax.spines["bottom"].set_color("#CBD5E1")
            ax.tick_params(colors="#334155")
            fig.tight_layout(pad=2)

            with st.container(border=True):
                st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.caption(
                f"Model prediction range shown: {y_min:.2f} to {y_max:.2f}. "
                "The line represents the trained Linear Regression model's "
                "predictions across the PM2.5 slider range."
            )

        st.caption(
            "This graph shows model-generated predictions, not live AQI readings. "
            "The vertical axis is scaled to the model's prediction range."
        )

        # LINEAR REGRESSION PARAMETERS
        # ---------------------------------------------

        st.markdown("### Linear Regression Parameters")

        a, b = st.columns(2)

        a.metric(
            "Coefficient",
            f"{model.coef_[0]:.4f}"
        )

        b.metric(
            "Intercept",
            f"{model.intercept_:.4f}"
        )

        st.latex(
            r"\widehat{AQI} = Intercept + "
            r"(Coefficient \times PM2.5)"
        )

# =====================================================
# 15. DELHI LIVE AIR-QUALITY MONITORING
# =====================================================

elif page == "Live Monitoring":

    render_html("""
    <div class="main-title">DELHI LIVE AIR MONITORING</div>
    <div class="subtitle">Current model-based estimates of major air pollutants</div>
    """)

    st.info(
        "Location: Delhi (28.6139° N, 77.2090° E). These are atmospheric-model "
        "estimates, not direct readings from a nearby CPCB monitoring station."
    )

    if st.button("↻ Refresh readings", key="refresh_delhi_air"):
        fetch_delhi_air_quality.clear()
        st.rerun()

    try:
        with st.spinner("Fetching the latest available air-quality data..."):
            air_data = fetch_delhi_air_quality()

        current = air_data.get("current", {})
        units = air_data.get("current_units", {})
        if not current or "time" not in current:
            st.warning("The air-quality service did not return current readings. Please try again later.")
        else:
            st.caption(f"Data timestamp (India time): {current['time'].replace('T', ' ')}")

            pollutant_info = [
                ("PM2.5", "pm2_5", "Fine particulate matter"),
                ("PM10", "pm10", "Coarse particulate matter"),
                ("Nitrogen dioxide (NO₂)", "nitrogen_dioxide", "Traffic and combustion-related pollutant"),
                ("Sulphur dioxide (SO₂)", "sulphur_dioxide", "Often associated with fuel combustion"),
                ("Ozone (O₃)", "ozone", "Ground-level ozone"),
                ("Carbon monoxide (CO)", "carbon_monoxide", "Combustion-related gas"),
            ]

            available = [item for item in pollutant_info if current.get(item[1]) is not None]
            if available:
                cols = st.columns(3)
                for index, (label, key, description) in enumerate(available):
                    value = current[key]
                    unit = units.get(key, "")
                    with cols[index % 3]:
                        st.metric(label, f"{value:.2f} {unit}".strip())
                        st.caption(description)

                st.markdown("### Pollutant concentration overview")
                chart_data = pd.DataFrame(
                    [{"Pollutant": label, "Concentration": current[key]}
                     for label, key, _ in available]
                ).set_index("Pollutant")
                st.bar_chart(chart_data, y="Concentration", use_container_width=True)
                st.caption(
                    "The chart compares reported concentrations only. Different pollutants "
                    "have different health standards, so bar height alone does not indicate "
                    "which pollutant is most harmful."
                )
            else:
                st.warning("No pollutant values were returned in the latest response.")

    except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as error:
        st.error("Live data could not be loaded right now. Check your internet connection and try again.")
        st.caption(f"Technical detail: {error}")
    except Exception as error:
        st.error("An unexpected problem occurred while loading live air-quality data.")
        st.caption(f"Technical detail: {error}")

    st.markdown("---")
    st.caption(
        "Data source: Open-Meteo Air Quality API (CAMS model data). "
        "This educational dashboard is not an official CPCB AQI bulletin or health advisory. "
        "Open-Meteo data is provided under CC BY 4.0."
    )
    st.markdown("[Open-Meteo Air Quality API documentation](https://open-meteo.com/en/docs/air-quality-api)")

# =====================================================
# 16. PREDICTION HISTORY
# =====================================================

elif page == "History":

    render_html("""
    <div class="main-title">
        PREDICTION HISTORY
    </div>

    <div class="subtitle">
        Review Your Previous Predictions
    </div>
    """)

    show_scene()

    if not st.session_state.history:

        st.info("No prediction history available yet.")

    else:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "DOWNLOAD PREDICTION HISTORY",
            data=csv_data,
            file_name="AQI_History.csv",
            mime="text/csv"
        )

        if st.button("CLEAR HISTORY"):

            st.session_state.history = []

            st.session_state.latest_prediction = None

            st.session_state.predicted_category = None

            st.rerun()
