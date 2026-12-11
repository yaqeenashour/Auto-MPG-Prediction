from pathlib import Path
import pandas as pd

# Part 1: Load the dataset
data_path = Path(__file__).resolve().parent / "auto_mpg.csv"

df = pd.read_csv(data_path, na_values=["?"])

# Part 2: Select numerical columns
numeric_data = df.select_dtypes(include="number")

# Part 3: Calculate descriptive statistics
statistics = pd.DataFrame({
    "Mean": numeric_data.mean(),
    "Median": numeric_data.median(),
    "Std": numeric_data.std()
})

# Part 4: Display results
print("Descriptive Statistics:")
print(statistics.round(2))
