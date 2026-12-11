# Predict with Regression 🚗

## Project Overview
Predict with Regression is a simple Machine Learning web application that uses Linear Regression to predict a vehicle's fuel efficiency based on its specifications.

The system allows users to enter vehicle information through a user-friendly web interface and receive a predicted fuel efficiency value measured in Miles Per Gallon (MPG).

## Project Objectives
- Understand and apply the Linear Regression algorithm.
- Work with a real-world tabular dataset.
- Perform Exploratory Data Analysis (EDA).
- Clean and preprocess data.
- Train and evaluate a Machine Learning model.
- Build a working web application for making predictions.

## Dataset
**Dataset Name:** Auto MPG Dataset

**Source:** UCI Machine Learning Repository

The dataset contains information about different vehicles, including:
- Cylinders
- Displacement
- Horsepower
- Weight
- Acceleration
- Model Year
- Origin
- MPG (Target Variable)

**Target Variable:** MPG (Miles Per Gallon)

## Technologies Used
- Python 3.12
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## Machine Learning Algorithm
**Linear Regression**

The model learns the relationship between vehicle specifications (input features) and fuel efficiency (MPG) to predict fuel consumption efficiency for new vehicles.

## Project Structure

```text
Predict-with-Regression/
│
├── data/
│   └── raw/
│       └── auto-mpg.data
│
├── notebooks/
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
│
├── models/
│
├── screenshots/
│
├── app/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/yaqeenashour/Auto-MPG-Prediction.git
```

2. Navigate to the project directory:

```bash
cd Predict-with-Regression
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the virtual environment:

**Windows:**
```bash
venv\Scripts\activate
```

5. Install the required libraries:

```bash
pip install -r requirements.txt
```

## Running the Application

The web application will be launched using Streamlit:

```bash
streamlit run app/app.py
```

## Model Evaluation

The model will be evaluated using the following regression metrics:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## Project Status
🚧 Currently in development.

## Course
Artificial Intelligence – Machine Learning Project