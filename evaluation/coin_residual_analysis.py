import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =====================================
# 1. Define Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "coin_features.xlsx"
OUTPUT_PATH = BASE_DIR / "evaluation" / "coin_residuals.xlsx"


# =====================================
# 2. Load Dataset
# =====================================

coin = pd.read_excel(DATA_PATH)

print("Coin dataset loaded successfully!")
print("Dataset shape:", coin.shape)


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

X = coin[features]
y = coin["Close"]


# =====================================
# 4. Define Walk-Forward Configuration
# =====================================

initial_train_size = int(len(X) * 0.6)

test_size = (len(X) - initial_train_size) // 5

all_results = []


# =====================================
# 5. Walk-Forward Prediction
# =====================================

for fold in range(5):

    start = initial_train_size + fold * test_size

    end = len(X) if fold == 4 else start + test_size

    X_train = X.iloc[:start]
    X_test = X.iloc[start:end]

    y_train = y.iloc[:start]
    y_test = y.iloc[start:end]

    model = LinearRegression()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Calculate residuals

    residuals = y_test.to_numpy() - predictions

    fold_results = pd.DataFrame({
        "Date": coin["Date"].iloc[start:end].to_numpy(),
        "Actual": y_test.to_numpy(),
        "Predicted": predictions,
        "Residual": residuals,
        "Absolute_Error": np.abs(residuals),
        "Percentage_Error": (
            np.abs(residuals) / np.abs(y_test.to_numpy())
        ) * 100,
        "Fold": fold + 1
    })

    all_results.append(fold_results)

    print(f"Fold {fold + 1} completed successfully!")


# =====================================
# 6. Combine All Results
# =====================================

results_df = pd.concat(
    all_results,
    ignore_index=True
)

print("\nTotal Predictions:", len(results_df))


# =====================================
# 7. Calculate Error Metrics
# =====================================

mean_error = results_df["Residual"].mean()

mae = mean_absolute_error(
    results_df["Actual"],
    results_df["Predicted"]
)

mse = mean_squared_error(
    results_df["Actual"],
    results_df["Predicted"]
)

rmse = np.sqrt(mse)

mape = results_df["Percentage_Error"].mean()

r2 = r2_score(
    results_df["Actual"],
    results_df["Predicted"]
)


print("\n========== Coin Residual Analysis ==========")

print("Mean Error:", mean_error)
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("MAPE (%):", mape)
print("R2:", r2)


# =====================================
# 8. Find Largest Prediction Errors
# =====================================

largest_errors = results_df.sort_values(
    by="Absolute_Error",
    ascending=False
).head(10)


print("\n========== Top 10 Largest Prediction Errors ==========")

print(
    largest_errors[
        [
            "Date",
            "Actual",
            "Predicted",
            "Residual",
            "Absolute_Error",
            "Percentage_Error",
            "Fold"
        ]
    ].to_string(index=False)
)


# =====================================
# 9. Calculate Error Metrics Per Fold
# =====================================

print("\n========== Error Analysis Per Fold ==========")

for fold in range(1, 6):

    fold_data = results_df[
        results_df["Fold"] == fold
    ]

    fold_mae = mean_absolute_error(
        fold_data["Actual"],
        fold_data["Predicted"]
    )

    fold_mape = fold_data["Percentage_Error"].mean()

    print(f"\nFold {fold}:")

    print("MAE:", fold_mae)

    print("MAPE (%):", fold_mape)


# =====================================
# 10. Save Results
# =====================================

with pd.ExcelWriter(OUTPUT_PATH) as writer:

    results_df.to_excel(
        writer,
        sheet_name="All Predictions",
        index=False
    )

    largest_errors.to_excel(
        writer,
        sheet_name="Largest Errors",
        index=False
    )


print("\nResidual analysis completed successfully!")

print("Results saved to:", OUTPUT_PATH)