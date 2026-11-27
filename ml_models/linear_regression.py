import pandas as pd

from pathlib import Path

from sklearn.linear_model import LinearRegression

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
# 5. Create Linear Regression Model
# =====================================

linear_model = LinearRegression()


# =====================================
# 6. Train Model
# =====================================

linear_model.fit(
    X_train,
    y_train
)

print("\nLinear Regression trained successfully!")


# =====================================
# 7. Make Predictions
# =====================================

linear_pred = linear_model.predict(X_test)


print("\nFirst 10 Predictions:")

print(linear_pred[:10])


# =====================================
# 8. Model Evaluation
# =====================================

linear_mae = mean_absolute_error(
    y_test,
    linear_pred
)

linear_mse = mean_squared_error(
    y_test,
    linear_pred
)

linear_rmse = linear_mse ** 0.5

linear_r2 = r2_score(
    y_test,
    linear_pred
)


print("\n========== Linear Regression Evaluation ==========")

print("MAE:", linear_mae)

print("MSE:", linear_mse)

print("RMSE:", linear_rmse)

print("R2:", linear_r2)


# =====================================
# 9. Display Coefficients
# =====================================

coefficient_df = pd.DataFrame({

    "Feature": features,

    "Coefficient": linear_model.coef_

})


print("\n========== Linear Regression Coefficients ==========")

print(coefficient_df.to_string(index=False))


print("\nIntercept:")

print(linear_model.intercept_)


# =====================================
# 10. Finish
# =====================================

print("\nLinear Regression Analysis Completed Successfully!")