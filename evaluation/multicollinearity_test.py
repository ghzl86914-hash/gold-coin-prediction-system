import pandas as pd
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


# =====================================
# 1. Define Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "gold_features.xlsx"

RESULTS_DIR = BASE_DIR / "reports" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# 2. Load Dataset
# =====================================

df = pd.read_excel(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# =====================================
# 3. Define Features
# =====================================

# Model 1: Five Features

features_1 = [
    "Close_Lag_1",
    "Close_Lag_2",
    "Close_Mean_7",
    "Price_Change",
    "Price_Momentum_3"
]


# Model 2: Three Features

features_2 = [
    "Close_Lag_1",
    "Close_Mean_7",
    "Price_Momentum_3"
]


y = df["Close"]


# =====================================
# 4. Walk-Forward Configuration
# =====================================

initial_train_size = int(len(df) * 0.6)

test_size = (len(df) - initial_train_size) // 5

print("\nWalk-Forward Configuration:")

print("Initial training size:", initial_train_size)

print("Test size:", test_size)


# =====================================
# 5. Store Results
# =====================================

results = {
    "Model 1 (Five Features)": [],
    "Model 2 (Three Features)": []
}

fold_results = []


# =====================================
# 6. Walk-Forward Validation
# =====================================

for fold in range(5):

    train_end = initial_train_size + fold * test_size

    test_end = len(df) if fold == 4 else train_end + test_size

    train_data = df.iloc[:train_end]

    test_data = df.iloc[train_end:test_end]

    print(f"\n========== Fold {fold + 1} ==========")

    print("Training Size:", len(train_data))

    print("Testing Size:", len(test_data))


    # ---------------------------------
    # Model 1: Five Features
    # ---------------------------------

    X_train_1 = train_data[features_1]

    X_test_1 = test_data[features_1]

    model_1 = LinearRegression()

    model_1.fit(
        X_train_1,
        train_data["Close"]
    )

    predictions_1 = model_1.predict(X_test_1)

    mae_1 = mean_absolute_error(
        test_data["Close"],
        predictions_1
    )

    results["Model 1 (Five Features)"].append(mae_1)


    # ---------------------------------
    # Model 2: Three Features
    # ---------------------------------

    X_train_2 = train_data[features_2]

    X_test_2 = test_data[features_2]

    model_2 = LinearRegression()

    model_2.fit(
        X_train_2,
        train_data["Close"]
    )

    predictions_2 = model_2.predict(X_test_2)

    mae_2 = mean_absolute_error(
        test_data["Close"],
        predictions_2
    )

    results["Model 2 (Three Features)"].append(mae_2)


    # ---------------------------------
    # Store Fold Results
    # ---------------------------------

    fold_results.append({

        "Fold": fold + 1,

        "Training Size": len(train_data),

        "Testing Size": len(test_data),

        "Five Features MAE": mae_1,

        "Three Features MAE": mae_2

    })


    # ---------------------------------
    # Print Fold Results
    # ---------------------------------

    print("Model 1 MAE:", f"{mae_1:,.2f}")

    print("Model 2 MAE:", f"{mae_2:,.2f}")


# =====================================
# 7. Calculate Final Results
# =====================================

print("\n========== Final Results ==========")

summary_results = []

for model_name, mae_values in results.items():

    average_mae = sum(mae_values) / len(mae_values)

    print("\n", model_name)

    for i, mae in enumerate(mae_values):

        print(f"Fold {i + 1} MAE: {mae:,.2f}")

    print("Average MAE:", f"{average_mae:,.2f}")

    summary_results.append({

        "Model": model_name,

        "Average MAE": average_mae

    })


# =====================================
# 8. Compare Models
# =====================================

avg_model_1 = sum(
    results["Model 1 (Five Features)"]
) / 5


avg_model_2 = sum(
    results["Model 2 (Three Features)"]
) / 5


print("\n========== Model Comparison ==========")

if avg_model_1 < avg_model_2:

    print("Model 1 performs better.")

    print("Five features are more suitable.")

elif avg_model_2 < avg_model_1:

    print("Model 2 performs better.")

    print("Three features are more suitable.")

else:

    print("Both models have equal performance.")


# =====================================
# 9. Save Results
# =====================================

fold_df = pd.DataFrame(fold_results)

summary_df = pd.DataFrame(summary_results)

output_path = RESULTS_DIR / "multicollinearity_test_results.xlsx"


with pd.ExcelWriter(output_path) as writer:

    fold_df.to_excel(
        writer,
        sheet_name="Fold Results",
        index=False
    )

    summary_df.to_excel(
        writer,
        sheet_name="Summary",
        index=False
    )


print("\nResults saved successfully!")

print("Output Path:", output_path)


# =====================================
# 10. Finish
# =====================================

print("\nMulticollinearity Test Completed Successfully!")