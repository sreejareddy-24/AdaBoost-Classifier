import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("adaboost_classifier.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Diabetes Prediction System")

st.write("AdaBoost Classification Model")

# Inputs
pregnancies = st.slider("Pregnancies", 0, 20, 1)

glucose = st.slider("Glucose Level", 0, 200, 100)

blood_pressure = st.slider("Blood Pressure", 0, 140, 70)

skin_thickness = st.slider("Skin Thickness", 0, 100, 20)

insulin = st.slider("Insulin", 0, 900, 80)

bmi = st.slider("BMI", 0.0, 70.0, 25.0)

dpf = st.slider("Diabetes Pedigree Function", 0.0, 3.0, 0.5)

age = st.slider("Age", 1, 100, 25)

# Prediction
if st.button("Predict"):

    input_data = np.array([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        dpf,
        age
    ]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("Diabetes Detected")
    else:
        st.success("No Diabetes Detected")