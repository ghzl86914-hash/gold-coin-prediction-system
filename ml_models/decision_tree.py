import pandas as pd

from pathlib import Path

from sklearn.tree import DecisionTreeRegressor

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
# 5. Create Decision Tree Model
# =====================================

decision_tree_model = DecisionTreeRegressor(
    random_state=42
)


# =====================================
# 6. Train Model
# =====================================

decision_tree_model.fit(
    X_train,
    y_train
)

print("\nDecision Tree trained successfully!")


# =====================================
# 7. Make Predictions
# =====================================

decision_tree_pred = decision_tree_model.predict(X_test)


print("\nFirst 10 Predictions:")

print(decision_tree_pred[:10])


# =====================================
# 8. Model Evaluation
# =====================================

decision_tree_mae = mean_absolute_error(
    y_test,
    decision_tree_pred
)

decision_tree_mse = mean_squared_error(
    y_test,
    decision_tree_pred
)

decision_tree_rmse = decision_tree_mse ** 0.5

decision_tree_r2 = r2_score(
    y_test,
    decision_tree_pred
)


print("\n========== Decision Tree Evaluation ==========")

print("MAE:", decision_tree_mae)

print("MSE:", decision_tree_mse)

print("RMSE:", decision_tree_rmse)

print("R2:", decision_tree_r2)


# =====================================
# 9. Feature Importance
# =====================================

feature_importance = pd.DataFrame({

    "Feature": features,

    "Importance": decision_tree_model.feature_importances_

})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)


print("\n========== Feature Importance ==========")

print(feature_importance.to_string(index=False))


# =====================================
# 10. Finish
# =====================================

print("\nDecision Tree Analysis Completed Successfully!")