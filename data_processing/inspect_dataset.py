import pandas as pd
from pathlib import Path


# =====================================
# 1. Define Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

GOLD_PATH = BASE_DIR / "dataset" / "gold_price_history.csv"
COIN_PATH = BASE_DIR / "dataset" / "sekee_price_history.csv"
EXCEL_PATH = BASE_DIR / "dataset" / "gold_coin_dataset.xlsx"


# =====================================
# 2. Load Datasets
# =====================================

gold = pd.read_csv(GOLD_PATH)
coin = pd.read_csv(COIN_PATH)

print("Datasets loaded successfully!")


# =====================================
# 3. Check Price Validity
# =====================================

def check_prices(df, name):

    print(f"\n========== {name} Dataset ==========")

    # Check Low <= High
    check1 = df["Low"] <= df["High"]

    # Check Open between Low and High
    check2 = (
        (df["Open"] >= df["Low"]) &
        (df["Open"] <= df["High"])
    )

    # Check Close between Low and High
    check3 = (
        (df["Close"] >= df["Low"]) &
        (df["Close"] <= df["High"])
    )

    print("Low <= High:", check1.all())

    print("Open between Low and High:", check2.all())

    print("Close between Low and High:", check3.all())

    invalid_rows = (~(check1 & check2 & check3)).sum()

    print("\nInvalid Rows:", invalid_rows)


# Check Gold and Coin
check_prices(gold, "Gold")

check_prices(coin, "Coin")


# =====================================
# 4. Check Trading Date Intervals
# =====================================

gold_excel = pd.read_excel(
    EXCEL_PATH,
    sheet_name="Gold"
)

gold_excel["Date"] = pd.to_datetime(
    gold_excel["Date"]
)

date_diff = gold_excel["Date"].diff().dt.days

print("\n========== Trading Date Intervals ==========")

print(date_diff.value_counts().sort_index())


print("\nDataset Inspection Completed Successfully!")