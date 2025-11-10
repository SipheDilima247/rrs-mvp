# src/streamlit_app.py
import streamlit as st
import pandas as pd
import plotly.express as px
import time
import joblib
from pit_optimizer import predict_pit_gain

st.set_page_config(page_title="RRS", layout="wide")
st.title("Real-Time Race Strategist (RRS)")
st.markdown("**GR Cup COTA 2024 | AI-Powered Pit Wall**")

# Load data
@st.cache_data
def load_data():
    return pd.read_parquet("data/processed_race.parquet").sort_values('timestamp')

df = load_data()
model = joblib.load("models/tire_deg_model.pkl")

# Sidebar
st.sidebar.header("Race Control")
current_lap = st.sidebar.slider("Current Lap", 1, 28, 14, 1)
tire_age = st.sidebar.slider("Tire Age (laps)", 0, 25, 10, 1)
replay = st.sidebar.checkbox("Live Replay Mode", True)

live_df = df[df['lap'] <= current_lap]

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Live Telemetry Stream")
    chart = st.empty()

    if replay:
        for lap in range(1, current_lap + 1):
            lap_data = df[df['lap'] == lap].head(50)
            if len(lap_data) == 0: continue
            with chart.container():
                fig = px.line(
                    lap_data, x='timestamp', y=['speed_kph', 'throttle', 'brake'],
                    title=f"Lap {lap} | P{int(lap_data['position'].mean() if 'position' in lap_data else 1)}"
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            time.sleep(0.3)
    else:
        fig = px.line(live_df, x='timestamp', y=['speed_kph', 'throttle', 'brake'],
                      color='driver', title="Full Race Telemetry")
        st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Pit Strategy")
    if st.button("Calculate Optimal Pit"):
        avg_lap_time = df[df['lap'] <= current_lap]['lap_time'].mean()
        rec = predict_pit_gain(current_lap, tire_age, avg_lap_time)
        if rec['gain_sec'] > 0:
            st.success(f"**{rec['action']}**")
        else:
            st.warning("Stay out — no gain")

    st.subheader("Caution Response")
    if st.button("Yellow Flag Trigger"):
        st.error("**CAUTION: Double-stack tires + short fill → maintain P1**")

    st.subheader("Driver Insight")
    st.info("Brake 12m later in **S3.a** → shave **0.12s**")

    st.metric("Tire Wear", f"{tire_age * 3.2:.1f}%", "+3.2%/lap")