from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# Part 1: Load and explore the dataset
def load_data():
    path = Path(__file__).resolve().parent / "auto_mpg.csv"
    return pd.read_csv(path)


# Part 2: Feature selection and data splitting
def prepare_data():
    df = load_data()

    df = df.drop(columns=["name"])

    X = df.drop(columns=["mpg"])
    y = df["mpg"]

    return train_test_split(
        X, y,
        test_size=0.30,
        random_state=42
    )


# Part 3: Data preprocessing
def build_preprocessor():
    numeric_features = [
        "cylinders",
        "displacement",
        "horsepower",
        "weight",
        "acceleration",
        "model_year"
    ]

    categorical_features = ["origin"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor


# Part 4: Test the preprocessing
if __name__== "__main__":
    df = load_data()

    print("Dataset shape:", df.shape)

    print("\nFirst five rows:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    X_train, X_test, y_train, y_test = prepare_data()

    print("\nTraining set:", X_train.shape)
    print("Testing set:", X_test.shape)

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("\nProcessed training set:", X_train_processed.shape)
    print("Processed testing set:", X_test_processed.shape)

    print("\nPreprocessing completed successfully!")