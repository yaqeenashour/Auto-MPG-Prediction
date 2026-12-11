
from pathlib import Path

import joblib
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from preprocessing import prepare_data, build_preprocessor


# 1. Load training and testing data
X_train, X_test, y_train, y_test = prepare_data()


# 2. Build the complete machine learning pipeline
model_pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("regressor", LinearRegression())
])


# 3. Train the model using training data only
model_pipeline.fit(X_train, y_train)


# 4. Save the trained pipeline
models_dir = Path(__file__).resolve().parent.parent / "models"
models_dir.mkdir(parents=True, exist_ok=True)

model_path = models_dir / "linear_regression_pipeline.joblib"

joblib.dump(model_pipeline, model_path)


# 5. Display training information
print("Linear Regression training completed successfully!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Model saved at:", model_path)
