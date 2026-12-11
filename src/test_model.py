from pathlib import Path
import joblib

model_path = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "linear_regression_pipeline.joblib"
)

model = joblib.load(model_path)

print("Model loaded successfully!")
print("Pipeline steps:", model.named_steps.keys())