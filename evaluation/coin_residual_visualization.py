import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# =====================================
# 1. Define Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "evaluation" / "coin_residuals.xlsx"

OUTPUT_DIR = BASE_DIR / "reports" / "coin_visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# 2. Load Residual Data
# =====================================

df = pd.read_excel(
    DATA_PATH,
    sheet_name="All Predictions"
)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)

print("Residual data loaded successfully!")
print("Dataset shape:", df.shape)


# =====================================
# 3. Actual vs Predicted Prices
# =====================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["Date"],
    df["Actual"],
    label="Actual Price"
)

plt.plot(
    df["Date"],
    df["Predicted"],
    label="Predicted Price",
    linestyle="--"
)

plt.title("Actual vs Predicted Coin Prices")

plt.xlabel("Date")
plt.ylabel("Price (Rial)")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted.png",
    dpi=300
)

plt.show()


# =====================================
# 4. Residuals Over Time
# =====================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["Date"],
    df["Residual"],
    label="Prediction Error"
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title("Coin Prediction Residuals Over Time")

plt.xlabel("Date")
plt.ylabel("Residual (Rial)")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "residuals_over_time.png",
    dpi=300
)

plt.show()


# =====================================
# 5. Residual Distribution
# =====================================

plt.figure(figsize=(10, 6))

plt.hist(
    df["Residual"],
    bins=40
)

plt.title("Distribution of Coin Prediction Errors")

plt.xlabel("Residual (Rial)")
plt.ylabel("Frequency")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "residual_distribution.png",
    dpi=300
)

plt.show()


# =====================================
# 6. Save Visualization Results
# =====================================

print("\nAll visualization charts created successfully!")

print("Charts saved in:", OUTPUT_DIR)