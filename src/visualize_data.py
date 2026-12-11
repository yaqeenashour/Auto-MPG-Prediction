
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Define dataset path
DATA_PATH = Path("auto_mpg.csv")

# 2. Load the dataset
df = pd.read_csv(DATA_PATH)

# 3. Get the target column
mpg = df["mpg"].dropna()

# 4. Calculate mean and median
mean_mpg = mpg.mean()
median_mpg = mpg.median()

print("MPG Distribution")
print("----------------")
print(f"Number of records: {len(mpg)}")
print(f"Mean MPG: {mean_mpg:.2f}")
print(f"Median MPG: {median_mpg:.2f}")

# 5. Create histogram
plt.figure(figsize=(10, 6))

plt.hist(
    mpg,
    bins=20,
    edgecolor="black",
    alpha=0.75
)

# 6. Add mean and median lines
plt.axvline(
    mean_mpg,
    linestyle="--",
    linewidth=2,
    label=f"Mean = {mean_mpg:.2f}"
)

plt.axvline(
    median_mpg,
    linestyle="-.",
    linewidth=2,
    label=f"Median = {median_mpg:.2f}"
)

# 7. Add chart labels
plt.title("Distribution of MPG")
plt.xlabel("Miles Per Gallon (MPG)")
plt.ylabel("Number of Cars")
plt.legend()
plt.grid(axis="y", alpha=0.3)

# 8. Save the chart
output_path = Path("screenshots/mpg_distribution.png")
output_path.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output_path, dpi=300, bbox_inches="tight")

plt.show()

print(f"\nChart saved successfully: {output_path}")
