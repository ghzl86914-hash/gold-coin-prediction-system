import pandas as pd
import joblib

from pathlib import Path
from sklearn.linear_model import LinearRegression


# =====================================
# 1. Set Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "coin_features.xlsx"

MODEL_PATH = BASE_DIR / "ml_models" / "final_coin_model.joblib"


# =====================================
# 2. Load Dataset
# =====================================

df = pd.read_excel(DATA_PATH)

print("Coin dataset loaded successfully!")
print("Dataset shape:", df.shape)


# =====================================
# 3. Define Features and Target
# =====================================

features = [
    "Close_Lag_1",
    "Close_Lag_2",
    "Close_Mean_7",
    "Price_Change",
    "Price_Momentum_3"
]

X = df[features]
y = df["Close"]


# Check missing values

if X.isnull().any().any() or y.isnull().any():
    raise ValueError("Dataset contains missing values!")


print("\nDataset prepared successfully!")
print("Number of Features:", len(features))
print("Training Samples:", len(X))


# =====================================
# 4. Train Final Model
# =====================================

model = LinearRegression()

model.fit(X, y)

print("\nFinal Coin Model trained successfully!")


# =====================================
# 5. Save Final Model
# =====================================

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

model_data = {
    "model": model,
    "features": features
}

joblib.dump(model_data, MODEL_PATH)

print("\nCoin model saved successfully!")


# =====================================
# 6. Load Saved Model
# =====================================

loaded_data = joblib.load(MODEL_PATH)

loaded_model = loaded_data["model"]
loaded_features = loaded_data["features"]


print("\nSaved coin model loaded successfully!")


# =====================================
# 7. Verify Saved Model
# =====================================

if loaded_features != features:
    raise ValueError("Saved features do not match!")

if not isinstance(loaded_model, LinearRegression):
    raise TypeError("Saved model has an unexpected type!")


print("\nModel verification completed successfully!")


# =====================================
# 8. Display Model Information
# =====================================

print("\n========== Final Coin Model Information ==========")

print("Model:", type(loaded_model).__name__)

print("Training Samples:", len(X))

print("Number of Features:", len(loaded_features))

print("Features:", loaded_features)


print("\nModel Intercept:")
print(loaded_model.intercept_)


print("\nModel Coefficients:")

for feature, coefficient in zip(
    loaded_features,
    loaded_model.coef_
):
    print(f"{feature}: {coefficient}")


# =====================================
# 9. Final Information
# =====================================

print("\nFinal Coin Model Training Completed Successfully!")

print("Model Path:", MODEL_PATH)