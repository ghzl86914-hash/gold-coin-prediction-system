import pandas as pd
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

DATA_PATH = BASE_DIR / "dataset" / "coin_features.xlsx"

OUTPUT_PATH = (
    BASE_DIR
    / "evaluation"
    / "coin_walk_forward_predictions.xlsx"
)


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

print("\nWalk-Forward Configuration:")

print("Initial training size:", initial_train_size)

print("Test window size:", test_size)


# =====================================
# 5. Store Evaluation Results
# =====================================

results = []

baseline_results = []

prediction_records = []


# =====================================
# 6. Walk-Forward Validation
# =====================================

for fold in range(5):

    start = initial_train_size + fold * test_size

    end = len(X) if fold == 4 else start + test_size

    # Split Training and Testing Data

    X_train = X.iloc[:start]

    X_test = X.iloc[start:end]

    y_train = y.iloc[:start]

    y_test = y.iloc[start:end]

    # Create and Train Model

    model = LinearRegression()

    model.fit(X_train, y_train)

    # Make Predictions

    predictions = model.predict(X_test)

    # Baseline Predictions

    baseline_predictions = X_test["Close_Lag_1"]

    # Evaluate Model

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    # Evaluate Baseline

    baseline_mae = mean_absolute_error(
        y_test,
        baseline_predictions
    )

    baseline_mse = mean_squared_error(
        y_test,
        baseline_predictions
    )

    baseline_r2 = r2_score(
        y_test,
        baseline_predictions
    )

    # Store Model Results

    results.append({

        "Fold": fold + 1,

        "Training Size": len(X_train),

        "Testing Size": len(X_test),

        "MAE": mae,

        "MSE": mse,

        "R2": r2

    })

    # Store Baseline Results

    baseline_results.append({

        "Fold": fold + 1,

        "MAE": baseline_mae,

        "MSE": baseline_mse,

        "R2": baseline_r2

    })

    # Store Individual Predictions

    for index, actual, predicted, baseline in zip(
        X_test.index,
        y_test,
        predictions,
        baseline_predictions
    ):

        prediction_records.append({

            "Date": coin.loc[index, "Date"],

            "Actual": actual,

            "Predicted": predicted,

            "Baseline": baseline,

            "Fold": fold + 1

        })

    # Print Results

    print(f"\n========== Fold {fold + 1} ==========")

    print("Training Size:", len(X_train))

    print("Testing Size:", len(X_test))

    print("\nModel Evaluation:")

    print("MAE:", mae)

    print("MSE:", mse)

    print("R2:", r2)

    print("\nBaseline Evaluation:")

    print("Baseline MAE:", baseline_mae)

    print("Baseline MSE:", baseline_mse)

    print("Baseline R2:", baseline_r2)


# =====================================
# 7. Calculate Average Metrics
# =====================================

results_df = pd.DataFrame(results)

baseline_df = pd.DataFrame(baseline_results)

predictions_df = pd.DataFrame(prediction_records)


print("\n========== Average Walk-Forward Evaluation ==========")

print("Average MAE:", results_df["MAE"].mean())

print("Average MSE:", results_df["MSE"].mean())

print("Average R2:", results_df["R2"].mean())


print("\n========== Average Baseline Evaluation ==========")

print("Average Baseline MAE:", baseline_df["MAE"].mean())

print("Average Baseline MSE:", baseline_df["MSE"].mean())

print("Average Baseline R2:", baseline_df["R2"].mean())


# =====================================
# 8. Save Prediction Results
# =====================================

with pd.ExcelWriter(OUTPUT_PATH) as writer:

    predictions_df.to_excel(
        writer,
        sheet_name="Predictions",
        index=False
    )

    results_df.to_excel(
        writer,
        sheet_name="Model Metrics",
        index=False
    )

    baseline_df.to_excel(
        writer,
        sheet_name="Baseline Metrics",
        index=False
    )


print("\nHistorical predictions saved successfully!")

print("Output file:", OUTPUT_PATH)

print("\nCoin Walk-Forward Validation Completed Successfully!")