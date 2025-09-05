import streamlit as st
import pickle
import numpy as np

# -------------------------
# Load Model, Features, and Encoder
# -------------------------
with open("weather_rf_model.pkl", "rb") as f:
    model, features, le = pickle.load(f)

# -------------------------
# Page Config
# -------------------------
st.set_page_config(
    page_title="Weather Prediction App",
    page_icon="🌦️",
    layout="centered"
)

st.title("🌦️ Weather Prediction App")
st.markdown(
    "<h4 style='color:#2E86C1;'>Predict weather conditions in Kanpur based on real parameters!</h4>",
    unsafe_allow_html=True
)

# -------------------------
# Sidebar Info
# -------------------------
st.sidebar.header("ℹ️ About")
st.sidebar.write(
    """
    This app uses a **Random Forest ML Model** trained on Kanpur weather data 📊  
    to predict whether the weather will be **Clear, Cloudy, or Rainy** 🌤️☁️🌧️
    """
)

# -------------------------
# User Inputs with Sliders
# -------------------------
st.subheader("🔽 Enter Weather Details")

user_inputs = []

for feat in features:
    if "max" in feat.lower() or "min" in feat.lower() or "temp" in feat.lower():
        value = st.slider(f"🌡️ Enter {feat} (°C)", 0, 50, 30)
    elif "humidity" in feat.lower():
        value = st.slider(f"💧 Enter {feat} (%)", 0, 100, 50)
    elif "pressure" in feat.lower():
        value = st.slider(f"🌪️ Enter {feat} (hPa)", 950, 1050, 1015)
    elif "wind" in feat.lower():
        value = st.slider(f"💨 Enter {feat} (km/h)", 0, 50, 10)
    elif "visibility" in feat.lower():
        value = st.slider(f"👀 Enter {feat} (km)", 0, 20, 10)
    else:
        value = st.number_input(f"{feat}", value=10.0)
    
    user_inputs.append(value)

input_array = np.array(user_inputs).reshape(1, -1)

# -------------------------
# Prediction Button
# -------------------------
if st.button("🔍 Predict Weather"):
    prediction = model.predict(input_array)
    predicted_label = le.inverse_transform(prediction)[0]
    
    st.markdown(
        f"<h3 style='color:#27AE60;'>✅ Predicted Weather Condition: {predicted_label}</h3>",
        unsafe_allow_html=True
    )
