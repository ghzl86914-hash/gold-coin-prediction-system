
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Set project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
DATASET_PATH = BASE_DIR / "dataset" / "gold_features.xlsx"

gold = pd.read_excel(DATASET_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", gold.shape)

# Select features
features = [
    "Close_Lag_1",
    "Close_Lag_2",
    "Close_Mean_7",
    "Price_Change",
    "Price_Momentum_3"
]

X = gold[features]
y = gold["Close"]

# Split dataset into training and testing (80/20)
split_index = int(len(gold) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nDataset prepared successfully!")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Create Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train model
rf_model.fit(X_train, y_train)

print("\nRandom Forest trained successfully!")

# Make predictions
rf_pred = rf_model.predict(X_test)

print("\nFirst 10 Predictions:")
print(rf_pred[:10])

# Evaluate model
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = np.sqrt(rf_mse)
rf_r2 = r2_score(y_test, rf_pred)

print("\n========== Random Forest Evaluation ==========")

print("MAE:", rf_mae)
print("MSE:", rf_mse)
print("RMSE:", rf_rmse)
print("R2:", rf_r2)

# Feature importance
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": rf_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== Feature Importance ==========")
print(importance_df.to_string(index=False))

print("\nRandom Forest Analysis Completed Successfully!")