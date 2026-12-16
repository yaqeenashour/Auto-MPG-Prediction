
from pathlib import Path

import joblib
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from preprocessing import prepare_data, build_preprocessor



X_train, X_test, y_train, y_test = prepare_data()



model_pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("regressor", LinearRegression())
])



model_pipeline.fit(X_train, y_train)



models_dir = Path(__file__).resolve().parent.parent / "models"
models_dir.mkdir(parents=True, exist_ok=True)

model_path = models_dir / "linear_regression_pipeline.joblib"

joblib.dump(model_pipeline, model_path)



print("Linear Regression training completed successfully!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Model saved at:", model_path)
