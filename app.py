import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Page config ---
st.set_page_config(
    page_title="Flight Price Predictor",
    page_icon="✈️",
    layout="centered"
)

# --- Load model artifacts ---
model = joblib.load('best_airline_model.pkl')
scaler = joblib.load('airline_scaler.pkl')
model_columns = joblib.load('model_columns.pkl')

# --- Custom styling ---
st.markdown("""
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        text-align: center;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #6B7280;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 600;
        margin-top: 1.5rem;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">✈️ Flight Price Category Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Enter your flight details to predict the price category</div>', unsafe_allow_html=True)

# --- Input form ---
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        airline = st.selectbox("✈️ Airline", ["Vistara", "GO FIRST", "IndiGo", "Air India", "SpiceJet"])
        source_city = st.selectbox("🛫 Source City", ["Delhi", "Mumbai", "Bangalore", "Chennai", "Kolkata"])
        stop = st.selectbox("🔁 Number of Stops", [0, 1, 2])
        flight_type = st.selectbox("💺 Class", ["economy", "business"])
        duration_minutes = st.number_input("⏱️ Duration (minutes)", min_value=30, max_value=1500, value=180)

    with col2:
        destination_city = st.selectbox("🛬 Destination City", ["Delhi", "Mumbai", "Bangalore", "Chennai", "Kolkata"])
        dep_time_of_day = st.selectbox("🌅 Departure Time", ["Late Night", "Early Morning", "Morning", "Afternoon", "Evening", "Night"])
        arr_time_of_day = st.selectbox("🌇 Arrival Time", ["Late Night", "Early Morning", "Morning", "Afternoon", "Evening", "Night"])
        journey_month = st.slider("📅 Journey Month", 1, 12, 6)
        journey_day = st.slider("📆 Journey Day", 1, 31, 15)

    journey_day_of_week = st.slider("📌 Day of Week (0=Monday)", 0, 6, 2)

    submitted = st.form_submit_button("🔮 Predict Price Category", use_container_width=True)

# --- Prediction logic ---
if submitted:
    input_dict = {col: 0 for col in model_columns}

    input_dict['stop'] = stop
    input_dict['type'] = 1 if flight_type == "business" else 0
    input_dict['duration_minutes'] = duration_minutes
    input_dict['journey_month'] = journey_month
    input_dict['journey_day'] = journey_day
    input_dict['journey_day_of_week'] = journey_day_of_week

    airline_col = f'airline_{airline}'
    source_col = f'source_city_{source_city}'
    dest_col = f'destination_city_{destination_city}'
    dep_col = f'dep_time_of_day_{dep_time_of_day}'
    arr_col = f'arr_time_of_day_{arr_time_of_day}'

    for col in [airline_col, source_col, dest_col, dep_col, arr_col]:
        if col in input_dict:
            input_dict[col] = 1

    input_df = pd.DataFrame([input_dict])[model_columns]
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]

    labels = {
        0: ("Cheap", "🟢", "#DCFCE7", "#166534"),
        1: ("Moderate", "🟡", "#FEF9C3", "#854D0E"),
        2: ("Expensive", "🟠", "#FFEDD5", "#9A3412"),
        3: ("Very Expensive", "🔴", "#FEE2E2", "#991B1B"),
    }
    label_text, emoji, bg_color, text_color = labels[prediction]

    st.markdown(
        f'<div class="result-box" style="background-color:{bg_color}; color:{text_color};">'
        f'{emoji} Predicted Price Category: {label_text}</div>',
        unsafe_allow_html=True
    )