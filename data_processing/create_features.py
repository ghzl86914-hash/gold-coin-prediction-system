import pandas as pd
from pathlib import Path


# =====================================
# 1. Define Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "dataset" / "gold_coin_dataset.xlsx"
OUTPUT_PATH = BASE_DIR / "dataset" / "gold_features.xlsx"


# =====================================
# 2. Load Gold Dataset
# =====================================

gold = pd.read_excel(
    INPUT_PATH,
    sheet_name="Gold"
)

print("Gold dataset loaded successfully!")


# =====================================
# 3. Sort Data by Date
# =====================================

gold = gold.sort_values("Date").reset_index(drop=True)


# =====================================
# 4. Create Features
# =====================================

gold["Close_Lag_1"] = gold["Close"].shift(1)

gold["Close_Lag_2"] = gold["Close"].shift(2)

gold["Close_Mean_7"] = (
    gold["Close"].shift(1).rolling(window=7).mean()
)

gold["Price_Change"] = (
    gold["Close"].shift(1) - gold["Close"].shift(2)
)

gold["Price_Volatility_7"] = (
    gold["Close"].shift(1).rolling(window=7).std()
)

gold["Price_Momentum_3"] = (
    gold["Close"].shift(1) - gold["Close"].shift(4)
)


# =====================================
# 5. Remove Missing Values
# =====================================

gold = gold.dropna().reset_index(drop=True)


# =====================================
# 6. Check Dataset
# =====================================

print("\nMissing Values:")
print(gold.isnull().sum())

print("\nDataset Shape:")
print(gold.shape)

print("\nFirst 12 Rows:")
print(gold[[
    "Date",
    "Close",
    "Close_Lag_1",
    "Close_Lag_2",
    "Close_Mean_7"
]].head(12))


# =====================================
# 7. Save Processed Dataset
# =====================================

gold.to_excel(OUTPUT_PATH, index=False)

print("\nFeatures created successfully!")

print("Output Path:", OUTPUT_PATH)