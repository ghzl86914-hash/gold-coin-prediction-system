import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# =====================================
# 1. Define Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

FIGURES_DIR = BASE_DIR / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# 2. Model Comparison Results
# =====================================

results = {
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Decision Tree (Depth=5)",
        "Random Forest",
        "Polynomial Regression",
        "SVR",
        "KNN",
        "Ridge Regression",
        "Lasso Regression",
        "Baseline"
    ],

    "MAE": [
        1778481.51,
        80041375.73,
        79499489.26,
        79572478.10,
        497273567.95,
        112227633.33,
        79192299.78,
        1853338.80,
        1778454.99,
        1769405.06
    ],

    "MSE": [
        9814475723298.807,
        1.142329852208105e16,
        1.1328596079802982e16,
        1.1343528509701236e16,
        5.835158571714852e17,
        1.7657347654075688e16,
        1.1275438595920842e16,
        10948276787775.41,
        9814098294487.11,
        9699814902984.906
    ],

    "R2": [
        0.9980611375,
        -1.2566875447,
        -1.2379789535,
        -1.2409288745,
        -114.2743197984,
        -2.4882320939,
        -1.2274776231,
        0.9978371536,
        0.9980612121,
        0.9980837889
    ]
}


df = pd.DataFrame(results)


# =====================================
# 3. Display Model Comparison
# =====================================

print("========== Model Comparison ==========")

print(df)


df = df.sort_values(by="MAE").reset_index(drop=True)

print("\n========== Sorted Model Comparison ==========")

print(df)


# =====================================
# 4. Plot MAE Comparison
# =====================================

plt.figure(figsize=(12, 6))

plt.bar(df["Model"], df["MAE"])

plt.title("Model Comparison - MAE")
plt.xlabel("Models")
plt.ylabel("Mean Absolute Error")

plt.xticks(rotation=45, ha="right")

plt.yscale("log")

plt.tight_layout()

mae_path = FIGURES_DIR / "model_comparison_mae.png"

plt.savefig(mae_path, dpi=300, bbox_inches="tight")

plt.close()

print("\nMAE plot saved:", mae_path)


# =====================================
# 5. Plot R2 Comparison
# =====================================

plt.figure(figsize=(12, 6))

plt.bar(df["Model"], df["R2"])

plt.title("Model Comparison - R2")
plt.xlabel("Models")
plt.ylabel("R2 Score")

plt.xticks(rotation=45, ha="right")

plt.axhline(y=0, linestyle="--")

plt.tight_layout()

r2_path = FIGURES_DIR / "model_comparison_r2.png"

plt.savefig(r2_path, dpi=300, bbox_inches="tight")

plt.close()

print("R2 plot saved:", r2_path)


print("\nModel Comparison Completed Successfully!")