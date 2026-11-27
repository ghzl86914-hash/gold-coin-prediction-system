import pandas as pd

from pathlib import Path

from sklearn.linear_model import Lasso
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
# 6. Create Lasso Regression Model
# =====================================

lasso_model = Lasso(
    alpha=1.0,
    max_iter=100000
)


# =====================================
# 7. Train Model
# =====================================

lasso_model.fit(
    X_train_scaled,
    y_train
)

print("\nLasso Regression trained successfully!")


# =====================================
# 8. Make Predictions
# =====================================

lasso_pred = lasso_model.predict(X_test_scaled)


print("\nFirst 10 Predictions:")

print(lasso_pred[:10])


# =====================================
# 9. Model Evaluation
# =====================================

lasso_mae = mean_absolute_error(
    y_test,
    lasso_pred
)

lasso_mse = mean_squared_error(
    y_test,
    lasso_pred
)

lasso_rmse = lasso_mse ** 0.5

lasso_r2 = r2_score(
    y_test,
    lasso_pred
)


print("\n========== Lasso Regression Evaluation ==========")

print("MAE:", lasso_mae)

print("MSE:", lasso_mse)

print("RMSE:", lasso_rmse)

print("R2:", lasso_r2)


# =====================================
# 10. Display Coefficients
# =====================================

coefficient_df = pd.DataFrame({

    "Feature": features,

    "Coefficient": lasso_model.coef_

})

print("\n========== Lasso Coefficients ==========")

print(coefficient_df.to_string(index=False))


print("\nIntercept:")

print(lasso_model.intercept_)


# =====================================
# 11. Finish
# =====================================

print("\nLasso Regression Analysis Completed Successfully!")