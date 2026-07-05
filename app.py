import streamlit as st
import pickle
import numpy as np

# =============================
# Load Model
# =============================
with open("diabetes_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load scaler if you used one
try:
    with open("scaler.pkl", "rb") as file:
        scaler = pickle.load(file)
    scaler_available = True
except:
    scaler_available = False

# =============================
# Page Configuration
# =============================
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

# =============================
# Title
# =============================
st.title("🩺 Diabetes Prediction System")

st.write("Enter the patient details below.")

st.divider()

# =============================
# Input Fields
# =============================

fasting = st.number_input(
    "Fasting Blood",
    value=0.0,
    format="%.2f"
)

bmi = st.number_input(
    "BMI",
    value=0.0,
    format="%.2f"
)

age = st.number_input(
    "Age",
    value=0.0,
    format="%.2f"
)

family = st.number_input(
    "Family History",
    value=0.0,
    format="%.2f"
)

hba1c = st.number_input(
    "HbA1c",
    value=0.0,
    format="%.2f"
)

# =============================
# Prediction Button
# =============================

if st.button("Predict"):

    data = np.array([
        [
            fasting,
            bmi,
            age,
            family,
            hba1c
        ]
    ])

    # Scale only if scaler exists
    if scaler_available:
        data = scaler.transform(data)

    prediction = model.predict(data)

    probability = model.predict_proba(data)

    confidence = np.max(probability) * 100

    st.divider()

    if prediction[0] == 1:
        st.error("Patient is likely to have Diabetes.")
    else:
        st.success("Patient is unlikely to have Diabetes.")

    st.write("### Prediction Probability")

    st.write(f"Confidence : **{confidence:.2f}%**")

    st.write("Probability")

    st.write(probability)