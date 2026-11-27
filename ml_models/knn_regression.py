import pandas as pd

from pathlib import Path

from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================
# 1. Set Project Directory
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "gold_features.xlsx"


# =====================================
# 2. Load Dataset
# =====================================

gold = pd.read_excel(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", gold.shape)


# =====================================
# 3. Select Features and Target
# =====================================

features = [
    "Close_Lag_1",
    "Close_Lag_2",
    "Close_Mean_7",
    "Price_Change",
    "Price_Momentum_3"
]

X = gold[features]

y = gold["Close"]


# =====================================
# 4. Split Dataset (80/20)
# =====================================

split_index = int(len(gold) * 0.8)

X_train = X.iloc[:split_index]

X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]

y_test = y.iloc[split_index:]


print("\nDataset prepared successfully!")

print("Training data:", X_train.shape)

print("Testing data:", X_test.shape)


# =====================================
# 5. Standardize Features
# =====================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


print("\nFeatures standardized successfully!")

print("First 5 scaled training samples:")

print(X_train_scaled[:5])


# =====================================
# 6. Create KNN Model
# =====================================

knn_model = KNeighborsRegressor(
    n_neighbors=5
)


# =====================================
# 7. Train Model
# =====================================

knn_model.fit(
    X_train_scaled,
    y_train
)

print("\nKNN trained successfully!")


# =====================================
# 8. Make Predictions
# =====================================

knn_pred = knn_model.predict(X_test_scaled)


print("\nFirst 10 Predictions:")

print(knn_pred[:10])


# =====================================
# 9. Model Evaluation
# =====================================

knn_mae = mean_absolute_error(
    y_test,
    knn_pred
)

knn_mse = mean_squared_error(
    y_test,
    knn_pred
)

knn_rmse = knn_mse ** 0.5

knn_r2 = r2_score(
    y_test,
    knn_pred
)


print("\n========== KNN Evaluation ==========")

print("MAE:", knn_mae)

print("MSE:", knn_mse)

print("RMSE:", knn_rmse)

print("R2:", knn_r2)


# =====================================
# 10. Finish
# =====================================

print("\nKNN Analysis Completed Successfully!")