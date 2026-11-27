import pandas as pd
from pathlib import Path

# =====================================
# 1. Define Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "gold_features.xlsx"
OUTPUT_PATH = BASE_DIR / "reports" / "gold_volatility.xlsx"


# =====================================
# 2. Load Gold Dataset
# =====================================

gold = pd.read_excel(DATA_PATH)

print("Gold dataset loaded successfully!")
print("Dataset shape:", gold.shape)


# =====================================
# 3. Calculate Price Returns
# =====================================

gold["Daily_Return"] = gold["Close"].pct_change() * 100


# =====================================
# 4. Calculate Rolling Volatility
# =====================================

gold["Volatility_7"] = (
    gold["Daily_Return"]
    .rolling(window=7)
    .std()
)


# =====================================
# 5. Define Volatility Thresholds
# =====================================

initial_size = int(len(gold) * 0.60)

initial_volatility = gold["Volatility_7"].iloc[:initial_size].dropna()

low_threshold = initial_volatility.quantile(0.33)
high_threshold = initial_volatility.quantile(0.66)

print("\nVolatility thresholds calculated:")
print("Low threshold:", low_threshold)
print("High threshold:", high_threshold)


# =====================================
# 6. Classify Market Volatility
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


gold["Market_Status"] = gold["Volatility_7"].apply(
    classify_volatility
)


# =====================================
# 7. Display Latest Market Status
# =====================================

latest = gold.iloc[-1]

print("\nLatest Gold Market Information:")
print("Date:", latest["Date"])
print("Close Price:", latest["Close"])
print("Volatility:", latest["Volatility_7"])
print("Market Status:", latest["Market_Status"])


# =====================================
# 8. Volatility Distribution
# =====================================

print("\nMarket Volatility Distribution:")
print(gold["Market_Status"].value_counts())


# =====================================
# 9. Save Results
# =====================================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

gold.to_excel(OUTPUT_PATH, index=False)

print("\nGold volatility analysis completed successfully!")
print("Results saved to:", OUTPUT_PATH)