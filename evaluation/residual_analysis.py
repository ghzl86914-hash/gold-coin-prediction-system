import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================
# 1. Define Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "gold_features.xlsx"

RESULTS_DIR = BASE_DIR / "reports" / "results"

FIGURES_DIR = BASE_DIR / "reports" / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# 2. Load Dataset
# =====================================

df = pd.read_excel(DATA_PATH)

print("Dataset loaded successfully!")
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

print("\nNumber of Features:", len(features))


# =====================================
# 4. Walk-Forward Configuration
# =====================================

initial_train_size = int(len(df) * 0.6)

test_size = (len(df) - initial_train_size) // 5

print("\nWalk-Forward Configuration:")

print("Initial Training Size:", initial_train_size)

print("Test Size:", test_size)


# =====================================
# 5. Store Predictions and Residuals
# =====================================

all_actual = []

all_predictions = []

all_residuals = []

all_dates = []

fold_results = []


# =====================================
# 6. Walk-Forward Validation
# =====================================

for fold in range(5):

    train_end = initial_train_size + fold * test_size

    test_end = len(df) if fold == 4 else train_end + test_size

    train_data = df.iloc[:train_end]

    test_data = df.iloc[train_end:test_end]

    X_train = train_data[features]

    X_test = test_data[features]

    y_train = train_data["Close"]

    y_test = test_data["Close"]


    # Train Model

    model = LinearRegression()

    model.fit(X_train, y_train)


    # Predict

    predictions = model.predict(X_test)


    # Calculate Residuals

    residuals = y_test.to_numpy() - predictions


    # Store Results

    all_actual.extend(y_test.tolist())

    all_predictions.extend(predictions.tolist())

    all_residuals.extend(residuals.tolist())

    all_dates.extend(test_data["Date"].tolist())


    # Fold Evaluation

    mae = mean_absolute_error(y_test, predictions)

    fold_results.append({

        "Fold": fold + 1,

        "Training Size": len(train_data),

        "Testing Size": len(test_data),

        "MAE": mae

    })


    print(f"\n========== Fold {fold + 1} ==========")

    print("Training Size:", len(train_data))

    print("Testing Size:", len(test_data))

    print("MAE:", f"{mae:,.2f}")


# =====================================
# 7. Convert Lists to NumPy Arrays
# =====================================

all_actual = np.array(all_actual)

all_predictions = np.array(all_predictions)

all_residuals = np.array(all_residuals)

all_dates = pd.to_datetime(all_dates)


# =====================================
# 8. Overall Evaluation
# =====================================

mae = mean_absolute_error(
    all_actual,
    all_predictions
)

mse = mean_squared_error(
    all_actual,
    all_predictions
)

rmse = np.sqrt(mse)

r2 = r2_score(
    all_actual,
    all_predictions
)

mean_residual = np.mean(all_residuals)


print("\n========== Overall Evaluation ==========")

print("MAE:", f"{mae:,.2f}")

print("MSE:", f"{mse:,.2f}")

print("RMSE:", f"{rmse:,.2f}")

print("R2:", r2)

print("Mean Residual:", f"{mean_residual:,.2f}")


# =====================================
# 9. Residual Statistics
# =====================================

print("\n========== Residual Statistics ==========")

print("Minimum Residual:", f"{np.min(all_residuals):,.2f}")

print("Maximum Residual:", f"{np.max(all_residuals):,.2f}")

print("Mean Residual:", f"{np.mean(all_residuals):,.2f}")

print("Standard Deviation:", f"{np.std(all_residuals):,.2f}")


# =====================================
# 10. Create Prediction Results
# =====================================

prediction_df = pd.DataFrame({

    "Date": all_dates,

    "Actual": all_actual,

    "Predicted": all_predictions,

    "Residual": all_residuals,

    "Absolute Error": np.abs(all_residuals)

})


# =====================================
# 11. Actual vs Predicted Plot
# =====================================

plt.figure(figsize=(12, 6))

plt.plot(
    all_actual,
    label="Actual Prices"
)

plt.plot(
    all_predictions,
    label="Predicted Prices"
)

plt.title("Actual vs Predicted Gold Prices")

plt.xlabel("Test Observations")

plt.ylabel("Gold Price (Rial)")

plt.legend()

plt.grid(True)

plt.tight_layout()

actual_path = FIGURES_DIR / "actual_vs_predicted.png"

plt.savefig(
    actual_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================
# 12. Residual Plot
# =====================================

plt.figure(figsize=(12, 6))

plt.scatter(
    all_predictions,
    all_residuals
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title("Residuals vs Predicted Values")

plt.xlabel("Predicted Prices")

plt.ylabel("Residuals")

plt.grid(True)

plt.tight_layout()

residual_path = FIGURES_DIR / "residual_plot.png"

plt.savefig(
    residual_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================
# 13. Residual Distribution
# =====================================

plt.figure(figsize=(10, 6))

plt.hist(
    all_residuals,
    bins=50
)

plt.title("Residual Distribution")

plt.xlabel("Residuals")

plt.ylabel("Frequency")

plt.grid(True)

plt.tight_layout()

distribution_path = FIGURES_DIR / "residual_distribution.png"

plt.savefig(
    distribution_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================
# 14. Save Numerical Results
# =====================================

summary_df = pd.DataFrame({

    "Metric": [
        "MAE",
        "MSE",
        "RMSE",
        "R2",
        "Mean Residual",
        "Minimum Residual",
        "Maximum Residual",
        "Residual Standard Deviation"
    ],

    "Value": [
        mae,
        mse,
        rmse,
        r2,
        mean_residual,
        np.min(all_residuals),
        np.max(all_residuals),
        np.std(all_residuals)
    ]

})


fold_df = pd.DataFrame(fold_results)


output_path = RESULTS_DIR / "residual_analysis_results.xlsx"


with pd.ExcelWriter(output_path) as writer:

    summary_df.to_excel(
        writer,
        sheet_name="Summary",
        index=False
    )

    fold_df.to_excel(
        writer,
        sheet_name="Fold Results",
        index=False
    )

    prediction_df.to_excel(
        writer,
        sheet_name="Predictions",
        index=False
    )


# =====================================
# 15. Finish
# =====================================

print("\n========== Saved Files ==========")

print("Actual vs Predicted:", actual_path)

print("Residual Plot:", residual_path)

print("Residual Distribution:", distribution_path)

print("Excel Results:", output_path)

print("\nAll Residual Analysis Tasks Completed Successfully!")