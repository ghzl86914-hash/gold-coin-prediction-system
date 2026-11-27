import pandas as pd
from pathlib import Path


# =====================================
# 1. Define Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "coin_features.xlsx"

OUTPUT_PATH = BASE_DIR / "reports" / "coin_volatility.xlsx"


# =====================================
# 2. Load Dataset
# =====================================

coin = pd.read_excel(DATA_PATH)

coin["Date"] = pd.to_datetime(coin["Date"])

coin = coin.sort_values("Date").reset_index(drop=True)

coin["Close"] = pd.to_numeric(
    coin["Close"],
    errors="coerce"
)

coin = coin.dropna(subset=["Close"]).reset_index(drop=True)

print("Coin dataset loaded successfully!")
print("Dataset shape:", coin.shape)


# =====================================
# 3. Calculate Percentage Changes
# =====================================

coin["Daily_Return"] = coin["Close"].pct_change() * 100

print("\nPercentage changes calculated successfully!")


# =====================================
# 4. Calculate Rolling Volatility
# =====================================

window_size = 7

coin["Volatility_7"] = (
    coin["Daily_Return"]
    .rolling(window=window_size)
    .std()
)

print("Rolling volatility calculated successfully!")


# =====================================
# 5. Define Training Data
# =====================================

initial_train_size = int(len(coin) * 0.6)

training_volatility = (
    coin["Volatility_7"]
    .iloc[:initial_train_size]
    .dropna()
)

if training_volatility.empty:
    raise ValueError("Not enough data to calculate volatility thresholds!")


# =====================================
# 6. Calculate Volatility Thresholds
# =====================================

low_threshold = training_volatility.quantile(0.33)

high_threshold = training_volatility.quantile(0.66)

print("\n========== Volatility Thresholds ==========")

print("Low Threshold:", low_threshold)

print("High Threshold:", high_threshold)


# =====================================
# 7. Classify Market Volatility
# =====================================

def classify_volatility(value):

    if pd.isna(value):
        return "Insufficient Data"

    elif value <= low_threshold:
        return "Low"

    elif value <= high_threshold:
        return "Medium"

    else:
        return "High"


coin["Market_Status"] = coin["Volatility_7"].apply(
    classify_volatility
)


# =====================================
# 8. Display Current Market Status
# =====================================

latest_record = coin.iloc[-1]

print("\n========== Current Coin Market Status ==========")

print("Last Date:", latest_record["Date"])

print("Last Closing Price:", latest_record["Close"])

print("Latest Volatility:", latest_record["Volatility_7"])

print("Market Status:", latest_record["Market_Status"])


# =====================================
# 9. Calculate Market Status Distribution
# =====================================

print("\n========== Market Status Distribution ==========")

status_distribution = coin["Market_Status"].value_counts()

print(status_distribution)


# =====================================
# 10. Save Results
# =====================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with pd.ExcelWriter(OUTPUT_PATH) as writer:

    coin.to_excel(
        writer,
        sheet_name="Volatility Analysis",
        index=False
    )

    status_distribution.to_frame(
        name="Number of Records"
    ).to_excel(
        writer,
        sheet_name="Status Distribution"
    )


print("\nCoin volatility analysis completed successfully!")

print("Results saved to:", OUTPUT_PATH)