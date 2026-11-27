
import pandas as pd
from pathlib import Path


# =====================================
# 1. Define Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

GOLD_PATH = BASE_DIR / "dataset" / "gold_price_history.csv"
COIN_PATH = BASE_DIR / "dataset" / "sekee_price_history.csv"
OUTPUT_PATH = BASE_DIR / "dataset" / "gold_coin_dataset.xlsx"


# =====================================
# 2. Read CSV Files
# =====================================

gold = pd.read_csv(GOLD_PATH)
coin = pd.read_csv(COIN_PATH)

print("CSV files loaded successfully!")


# =====================================
# 3. Convert Date Columns
# =====================================

gold["Date"] = pd.to_datetime(gold["Date"])
coin["Date"] = pd.to_datetime(coin["Date"])


# =====================================
# 4. Create Excel Dataset
# =====================================

with pd.ExcelWriter(OUTPUT_PATH) as writer:

    gold.to_excel(
        writer,
        sheet_name="Gold",
        index=False
    )

    coin.to_excel(
        writer,
        sheet_name="Coin",
        index=False
    )


print("\nExcel file created successfully!")
print("Output Path:", OUTPUT_PATH)