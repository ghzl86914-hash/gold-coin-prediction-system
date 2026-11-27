
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.svm import SVR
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

# Create SVR model
svr_model = SVR(
    kernel="rbf",
    C=100,
    epsilon=0.1
)

# Train model
svr_model.fit(X_train_scaled, y_train)

print("\nSVR trained successfully!")

# Make predictions
svr_pred = svr_model.predict(X_test_scaled)

print("\nFirst 10 Predictions:")
print(svr_pred[:10])

# Evaluate model
svr_mae = mean_absolute_error(y_test, svr_pred)
svr_mse = mean_squared_error(y_test, svr_pred)
svr_rmse = np.sqrt(svr_mse)
svr_r2 = r2_score(y_test, svr_pred)

print("\n========== SVR Evaluation ==========")

print("MAE:", svr_mae)
print("MSE:", svr_mse)
print("RMSE:", svr_rmse)
print("R2:", svr_r2)

print("\nSVR Analysis Completed Successfully!")