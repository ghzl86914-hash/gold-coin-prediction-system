import pandas as pd
import numpy as np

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

features = [
    "Close_Lag_1",
    "Close_Lag_2",
    "Close_Mean_7",
    "Price_Change",
    "Price_Momentum_3"
]


# =====================================
# 4. Walk-Forward Configuration
# =====================================

initial_train_size = int(len(df) * 0.6)

test_size = (len(df) - initial_train_size) // 5

print("\nWalk-Forward Configuration:")

print("Initial Training Size:", initial_train_size)

print("Test Size:", test_size)


# =====================================
# 5. Store Results
# =====================================

all_results = []

fold_summary = []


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


    # Calculate Absolute and Percentage Errors

    absolute_errors = np.abs(residuals)

    percentage_errors = (
        absolute_errors / np.abs(y_test.to_numpy())
    ) * 100


    # Store Fold Results

    results = pd.DataFrame({

        "Date": test_data["Date"].values,

        "Actual": y_test.values,

        "Predicted": predictions,

        "Residual": residuals,

        "Absolute_Error": absolute_errors,

        "Percentage_Error": percentage_errors,

        "Fold": fold + 1

    })


    all_results.append(results)


    # Fold Evaluation

    mae = mean_absolute_error(
        y_test,
        predictions
    )


    fold_summary.append({

        "Fold": fold + 1,

        "Training Size": len(train_data),

        "Testing Size": len(test_data),

        "MAE": mae,

        "Mean Percentage Error": np.mean(percentage_errors)

    })


    print(f"\n========== Fold {fold + 1} ==========")

    print("Training Size:", len(train_data))

    print("Testing Size:", len(test_data))

    print("MAE:", f"{mae:,.2f}")


# =====================================
# 7. Combine Results
# =====================================

final_results = pd.concat(
    all_results,
    ignore_index=True
)


# =====================================
# 8. Find Largest Errors
# =====================================

worst_errors = final_results.sort_values(
    by="Absolute_Error",
    ascending=False
)


print("\n========== Top 10 Largest Errors ==========")

print(

    worst_errors[

        [
            "Date",
            "Actual",
            "Predicted",
            "Residual",
            "Absolute_Error",
            "Percentage_Error",
            "Fold"
        ]

    ].head(10).to_string(index=False)

)


# =====================================
# 9. Overall Error Statistics
# =====================================

overall_mae = mean_absolute_error(
    final_results["Actual"],
    final_results["Predicted"]
)

mean_percentage_error = final_results[
    "Percentage_Error"
].mean()

maximum_error = final_results[
    "Absolute_Error"
].max()


print("\n========== Overall Error Statistics ==========")

print("Total Predictions:", len(final_results))

print("Overall MAE:", f"{overall_mae:,.2f}")

print("Mean Percentage Error:", f"{mean_percentage_error:.4f}%")

print("Maximum Absolute Error:", f"{maximum_error:,.2f}")


# =====================================
# 10. Create Summary DataFrames
# =====================================

fold_df = pd.DataFrame(fold_summary)

overall_df = pd.DataFrame({

    "Metric": [

        "Total Predictions",

        "Overall MAE",

        "Mean Percentage Error",

        "Maximum Absolute Error"

    ],

    "Value": [

        len(final_results),

        overall_mae,

        mean_percentage_error,

        maximum_error

    ]

})


# =====================================
# 11. Save Results
# =====================================

OUTPUT_PATH = RESULTS_DIR / "error_analysis_results.xlsx"


with pd.ExcelWriter(OUTPUT_PATH) as writer:

    final_results.to_excel(

        writer,

        sheet_name="All Predictions",

        index=False

    )

    worst_errors.head(10).to_excel(

        writer,

        sheet_name="Top 10 Errors",

        index=False

    )

    fold_df.to_excel(

        writer,

        sheet_name="Fold Summary",

        index=False

    )

    overall_df.to_excel(

        writer,

        sheet_name="Overall Summary",

        index=False

    )


# =====================================
# 12. Finish
# =====================================

print("\nError Analysis Completed Successfully!")

print("Results saved to:", OUTPUT_PATH)