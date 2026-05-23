import streamlit as st
import pandas as pd
import pickle
import numpy as np

# 1. Page Configuration
st.set_page_config(page_title="Crop Predictor", page_icon="🌾", layout="wide")

# 2. Load the saved model, encoder, and dataset (for looking up alternative crops)
@st.cache_resource
def load_files():
    model = pickle.load(open('crop_model.pkl', 'rb'))
    le = pickle.load(open('label_encoder.pkl', 'rb'))
    df = pd.read_csv('Crop_Predictor_Ultimate_Dataset.csv')
    return model, le, df

model, le, df = load_files()

# 3. Web App Header
st.title("🌾 Crop Predictor")
st.markdown("Enter your land and environmental details below. Fields marked with **(*) are mandatory**.")

# 4. Layout using columns
col1, col2 = st.columns(2)

with col1:
    st.header("📍 Mandatory Inputs")
    land_type = st.selectbox("Land Type *", ['Sandy', 'Loamy', 'Clayey', 'Black', 'Alluvial', 'Red'])
    acres = st.number_input("Land Size (Acres) *", min_value=1.0, value=10.0, step=1.0)
    ph = st.number_input("Soil pH Value (e.g., 6.5) *", min_value=1.0, max_value=14.0, value=6.5, step=0.1)
    rainfall = st.number_input("Average Rainfall (mm) *", min_value=0.0, value=800.0, step=10.0)
    temperature = st.number_input("Temperature (°C) *", min_value=0.0, value=25.0, step=1.0)
    moisture = st.number_input("Soil Moisture (%) *", min_value=0.0, max_value=100.0, value=50.0, step=1.0)

with col2:
    st.header("🧪 Optional Inputs (NPK & Humidity)")
    st.info("If you don't know these values, leave them as 0. The AI will use standard averages.")
    
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=0.0, step=1.0)
    nitrogen = st.number_input("Nitrogen (N)", min_value=0, value=0, step=1)
    phosphorus = st.number_input("Phosphorus (P)", min_value=0, value=0, step=1)
    potassium = st.number_input("Potassium (K)", min_value=0, value=0, step=1)

# 5. Prediction Logic
st.markdown("---")
if st.button("🚀 Predict Best Crop", type="primary"):
    
    # --- Handle Optional Values (Data Imputation) ---
    # If the user left them as 0, replace them with the dataset averages
    final_humidity = 60.0 if humidity == 0 else humidity
    final_n = 75 if nitrogen == 0 else nitrogen
    final_p = 48 if phosphorus == 0 else phosphorus
    final_k = 50 if potassium == 0 else potassium
    
    # --- Encode the text input ---
    encoded_land = le.transform([land_type])[0]
    
    # --- Create the input array ---
    # Order MUST match train.py: Land, pH, Rain, Moisture, Temp, Hum, N, P, K, Acres
    user_input = np.array([[encoded_land, ph, rainfall, moisture, temperature, 
                            final_humidity, final_n, final_p, final_k, acres]])
    
    # --- Make Prediction ---
    prediction = model.predict(user_input)
    best_crop = prediction[0]
    
    # --- Find Alternative Options ---
    # Look up the predicted crop in the dataset to find other crops that grow in similar conditions
    similar_conditions = df[df['Best_Crop'] == best_crop]['Recommended_Crops'].mode()[0]
    
    # --- Display Results ---
    st.success(f"### 🎯 The Best Crop for your land is: **{best_crop}**")
    st.write(f"**Other suitable crops for these exact conditions include:** {similar_conditions}")
    
    if humidity == 0 or nitrogen == 0:
        st.caption("*(Note: Missing N-P-K or Humidity values were auto-filled with regional averages for this prediction).*")