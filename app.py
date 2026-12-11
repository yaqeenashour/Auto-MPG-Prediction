import streamlit as st
import pandas as pd

# Part 1: Page configuration
st.set_page_config(
    page_title="Auto MPG Prediction",
    page_icon="🚗",
    layout="centered"
)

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

# Part 4: Prediction button
if st.button("Predict MPG"):
    st.subheader("Entered Car Specifications")
    st.dataframe(input_data)
    st.info("Prediction model will be connected later.")