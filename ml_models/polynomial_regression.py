
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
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

# Create polynomial features
poly = PolynomialFeatures(
    degree=2,
    include_bias=False
)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

print("\nPolynomial features created successfully!")
print("Original features:", X_train.shape)
print("Polynomial features:", X_train_poly.shape)

# Create model
poly_model = LinearRegression()

# Train model
poly_model.fit(X_train_poly, y_train)

print("\nPolynomial Regression trained successfully!")

# Make predictions
poly_pred = poly_model.predict(X_test_poly)

print("\nFirst 10 Predictions:")
print(poly_pred[:10])

# Evaluate model
poly_mae = mean_absolute_error(y_test, poly_pred)
poly_mse = mean_squared_error(y_test, poly_pred)
poly_rmse = np.sqrt(poly_mse)
poly_r2 = r2_score(y_test, poly_pred)

print("\n========== Polynomial Regression Evaluation ==========")

print("MAE:", poly_mae)
print("MSE:", poly_mse)
print("RMSE:", poly_rmse)
print("R2:", poly_r2)

print("\nPolynomial Regression Analysis Completed Successfully!")