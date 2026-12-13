from pathlib import Path
import sys
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(str(Path(__file__).resolve().parent.parent))
from preprocessing import prepare_data

X_train, X_test, y_train, y_test = prepare_data()

model_path = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "linear_regression_pipeline.joblib"
)
model = joblib.load(model_path)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2: {r2:.4f}")
