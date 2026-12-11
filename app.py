from pathlib import Path

import streamlit as st
import pandas as pd
import joblib

# Part 1: Page configuration
st.set_page_config(
    page_title="Auto MPG Prediction",
    page_icon="🚗",
    layout="centered"
)

# Load the trained model
@st.cache_resource
def load_model():
    model_path = (
        Path(__file__).resolve().parent
        / "models"
        / "linear_regression_pipeline.joblib"
    )

    return joblib.load(model_path)


model = load_model()

st.title("🚗 Auto MPG Prediction")
st.write("Enter the car specifications to predict fuel efficiency.")

# Part 2: User input
st.header("Car Specifications")

cylinders = st.selectbox(
    "Cylinders", [3, 4, 5, 6, 8]
)

displacement = st.number_input(
    "Displacement", min_value=68.0,
    max_value=455.0, value=140.0
)

horsepower = st.number_input(
    "Horsepower", min_value=46.0,
    max_value=230.0, value=90.0
)

weight = st.number_input(
    "Weight (lbs)", min_value=1613,
    max_value=5140, value=2500
)

acceleration = st.number_input(
    "Acceleration", min_value=8.0,
    max_value=24.8, value=15.0
)

model_year = st.slider(
    "Model Year", 1970, 1982, 1980
)

origin = st.selectbox(
    "Origin", ["usa", "europe", "japan"]
)

# Part 3: Prepare user input
input_data = pd.DataFrame({
    "cylinders": [cylinders],
    "displacement": [displacement],
    "horsepower": [horsepower],
    "weight": [weight],
    "acceleration": [acceleration],
    "model_year": [model_year - 1900],
    "origin": [origin]
})

# Part 4: Prediction
if st.button("Predict MPG"):

    prediction = model.predict(input_data)[0]

    st.subheader("Entered Car Specifications")
    st.dataframe(input_data)

    st.success(
        f"Predicted Fuel Efficiency: {prediction:.2f} MPG"
    )