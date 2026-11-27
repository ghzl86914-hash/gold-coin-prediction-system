
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Set project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATASET_PATH = BASE_DIR / "dataset" / "gold_features.xlsx"

# Load dataset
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

# Standardize features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeatures standardized successfully!")
print("First 5 scaled training samples:")
print(X_train_scaled[:5])

# Create Ridge Regression model
ridge_model = Ridge(alpha=1.0)

# Train model
ridge_model.fit(X_train_scaled, y_train)

print("\nRidge Regression trained successfully!")

# Make predictions
ridge_pred = ridge_model.predict(X_test_scaled)

print("\nFirst 10 Predictions:")
print(ridge_pred[:10])

# Evaluate model
ridge_mae = mean_absolute_error(y_test, ridge_pred)
ridge_mse = mean_squared_error(y_test, ridge_pred)
ridge_rmse = np.sqrt(ridge_mse)
ridge_r2 = r2_score(y_test, ridge_pred)

print("\n========== Ridge Regression Evaluation ==========")

print("MAE:", ridge_mae)
print("MSE:", ridge_mse)
print("RMSE:", ridge_rmse)
print("R2:", ridge_r2)

# Display coefficients
coefficients_df = pd.DataFrame({
    "Feature": features,
    "Coefficient": ridge_model.coef_
})

print("\n========== Ridge Regression Coefficients ==========")
print(coefficients_df.to_string(index=False))

print("\nIntercept:")
print(ridge_model.intercept_)

print("\nRidge Regression Analysis Completed Successfully!")