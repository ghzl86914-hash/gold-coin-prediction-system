import pandas as pd
from pathlib import Path


# =====================================
# 1. Define Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "dataset" / "gold_coin_dataset.xlsx"
OUTPUT_PATH = BASE_DIR / "dataset" / "coin_features.xlsx"


# =====================================
# 2. Load Coin Dataset
# =====================================

coin = pd.read_excel(
    INPUT_PATH,
    sheet_name="Coin"
)

print("Coin dataset loaded successfully!")


# =====================================
# 3. Sort Data by Date
# =====================================

coin = coin.sort_values("Date").reset_index(drop=True)


# =====================================
# 4. Create Features
# =====================================

coin["Close_Lag_1"] = coin["Close"].shift(1)

coin["Close_Lag_2"] = coin["Close"].shift(2)

coin["Close_Mean_7"] = (
    coin["Close"].shift(1).rolling(window=7).mean()
)

coin["Price_Change"] = (
    coin["Close"].shift(1) - coin["Close"].shift(2)
)

coin["Price_Volatility_7"] = (
    coin["Close"].shift(1).rolling(window=7).std()
)

coin["Price_Momentum_3"] = (
    coin["Close"].shift(1) - coin["Close"].shift(4)
)


# =====================================
# 5. Remove Missing Values
# =====================================

coin = coin.dropna().reset_index(drop=True)


# =====================================
# 6. Check Dataset
# =====================================

print("\nMissing Values:")
print(coin.isnull().sum())

print("\nDataset Shape:")
print(coin.shape)

print("\nFirst 12 Rows:")
print(coin[[
    "Date",
    "Close",
    "Close_Lag_1",
    "Close_Lag_2",
    "Close_Mean_7"
]].head(12))


# =====================================
# 7. Save Processed Dataset
# =====================================

coin.to_excel(OUTPUT_PATH, index=False)

print("\nCoin features created successfully!")

print("Output Path:", OUTPUT_PATH)