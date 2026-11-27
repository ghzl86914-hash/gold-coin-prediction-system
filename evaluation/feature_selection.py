import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from itertools import combinations

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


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

gold = pd.read_excel(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", gold.shape)


# =====================================
# 3. Define Available Features
# =====================================

features = [
    "Close_Lag_1",
    "Close_Lag_2",
    "Close_Mean_7",
    "Price_Change",
    "Price_Volatility_7",
    "Price_Momentum_3"
]

y = gold["Close"]

print("Available features:", len(features))
print("Target shape:", y.shape)


# =====================================
# 4. Generate Feature Combinations
# =====================================

all_combinations = []

for r in range(1, len(features) + 1):

    current_combinations = combinations(features, r)

    all_combinations.extend(current_combinations)


print("\nFeature Combinations Generated:")
print("Total combinations:", len(all_combinations))


# =====================================
# 5. Walk-Forward Configuration
# =====================================

initial_train_size = int(len(gold) * 0.6)

test_size = (len(gold) - initial_train_size) // 5

print("\nWalk-Forward Configuration:")
print("Initial training size:", initial_train_size)
print("Test window size:", test_size)


# =====================================
# 6. Evaluate Feature Combinations
# =====================================

results = []

for combination in all_combinations:

    X = gold[list(combination)]

    fold_mae = []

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

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        fold_mae.append(mae)

    average_mae = sum(fold_mae) / len(fold_mae)

    results.append({
        "Features": list(combination),
        "Number of Features": len(combination),
        "Average MAE": average_mae
    })


print("\nAll combinations evaluated successfully!")
print("Total evaluated:", len(results))


# =====================================
# 7. Sort and Display Results
# =====================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Average MAE",
    ascending=True
).reset_index(drop=True)


print("\nTop 10 Feature Combinations:")

print(
    results_df.head(10).to_string(index=False)
)


# =====================================
# 8. Select Best Combination
# =====================================

best_result = results_df.iloc[0]

best_features = best_result["Features"]

print("\nBest Feature Combination:")

print("Features:", best_features)

print("Number of Features:", best_result["Number of Features"])

print("Average MAE:", best_result["Average MAE"])


# =====================================
# 9. Save Feature Selection Results
# =====================================

output_path = RESULTS_DIR / "feature_selection_results.xlsx"

results_df.to_excel(
    output_path,
    index=False
)

print("\nFeature Selection Results Saved Successfully!")

print("File Location:", output_path)


# =====================================
# 10. Calculate Feature Importance
# =====================================

X_best = gold[best_features]

feature_importance = []

for fold in range(5):

    start = initial_train_size + fold * test_size

    end = len(X_best) if fold == 4 else start + test_size

    X_train = X_best.iloc[:start]

    y_train = y.iloc[:start]

    # Standardize features

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    # Train model

    model = LinearRegression()

    model.fit(X_train_scaled, y_train)

    # Store absolute coefficients

    feature_importance.append(
        abs(model.coef_)
    )


# Calculate average importance

importance_df = pd.DataFrame(
    feature_importance,
    columns=best_features
)

average_importance = importance_df.mean()

# Sort features by importance

average_importance = average_importance.sort_values(
    ascending=False
)


print("\nFeature Importance:")

print(average_importance)


# =====================================
# 11. Plot Feature Importance
# =====================================

plt.figure(figsize=(10, 6))

average_importance.sort_values().plot(
    kind="barh"
)

plt.title("Feature Importance")

plt.xlabel("Average Absolute Coefficient")

plt.ylabel("Features")

plt.tight_layout()

importance_path = FIGURES_DIR / "feature_importance.png"

plt.savefig(
    importance_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nFeature Importance Plot Saved:")
print(importance_path)


# =====================================
# 12. Calculate Correlation Matrix
# =====================================

correlation_matrix = gold[best_features].corr()

print("\nCorrelation Matrix:")

print(correlation_matrix.round(5).to_string())


# =====================================
# 13. Calculate VIF
# =====================================

vif_results = []

for feature in best_features:

    other_features = [
        item for item in best_features
        if item != feature
    ]

    X_vif = gold[other_features]

    y_vif = gold[feature]

    model = LinearRegression()

    model.fit(X_vif, y_vif)

    r_squared = model.score(X_vif, y_vif)

    if r_squared >= 1 - 1e-12:

        vif = float("inf")

    else:

        vif = 1 / (1 - r_squared)

    vif_results.append({
        "Feature": feature,
        "VIF": vif
    })


vif_df = pd.DataFrame(vif_results)

print("\nVariance Inflation Factor (VIF):")

print(vif_df.to_string(index=False))


# =====================================
# 14. Finish
# =====================================

print("\nFeature Selection Analysis Completed Successfully!")