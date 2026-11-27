from pathlib import Path

import pandas as pd
from django.conf import settings


# =====================================
# 1. Load Gold Dataset
# =====================================

def load_gold_data():

    dataset_path = (
        Path(settings.BASE_DIR)
        / 'dataset'
        / 'gold_features.xlsx'
    )

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Gold dataset file not found: {dataset_path}"
        )

    df = pd.read_excel(dataset_path)

    if df.empty:
        raise ValueError("Gold dataset is empty.")

    return df


# =====================================
# 2. Load Coin Dataset
# =====================================

def load_coin_data():

    dataset_path = (
        Path(settings.BASE_DIR)
        / 'dataset'
        / 'coin_features.xlsx'
    )

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Coin dataset file not found: {dataset_path}"
        )

    df = pd.read_excel(dataset_path)

    if df.empty:
        raise ValueError("Coin dataset is empty.")

    return df


# =====================================
# 3. Build Features for Next Prediction
# =====================================

def build_next_features(df, features):

    close = pd.to_numeric(
        df['Close'],
        errors='coerce'
    )

    if len(close) < 7 or close.tail(7).isna().any():
        raise ValueError(
            "At least 7 valid closing prices are required."
        )

    last_close = close.iloc[-1]
    previous_close = close.iloc[-2]
    close_four_records_ago = close.iloc[-4]

    feature_values = {
        'Close_Lag_1': last_close,
        'Close_Lag_2': previous_close,
        'Close_Mean_7': close.tail(7).mean(),
        'Price_Change': last_close - previous_close,
        'Price_Momentum_3': (
            last_close - close_four_records_ago
        ),
    }

    return pd.DataFrame(
        [[feature_values[name] for name in features]],
        columns=features
    )


# =====================================
# 4. Build Coin Prediction Features
# =====================================

def build_next_coin_features(df, features):

    return build_next_features(df, features)


# =====================================
# 5. Load Volatility Analysis
# =====================================

def load_volatility_data(asset):

    if asset not in ['gold', 'coin']:
        raise ValueError(
            "Asset must be either 'gold' or 'coin'."
        )

    report_path = (
        Path(settings.BASE_DIR)
        / 'reports'
        / f'{asset}_volatility.xlsx'
    )

    if not report_path.exists():
        raise FileNotFoundError(
            f"Volatility report not found: {report_path}"
        )

    df = pd.read_excel(report_path)

    if df.empty:
        raise ValueError(
            f"{asset.capitalize()} volatility report is empty."
        )

    required_columns = [
        'Date',
        'Close',
        'Volatility_7',
        'Market_Status'
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in volatility report: {missing_columns}"
        )

    return df


# =====================================
# 6. Load Gold Volatility
# =====================================

def load_gold_volatility():

    return load_volatility_data('gold')


# =====================================
# 7. Load Coin Volatility
# =====================================

def load_coin_volatility():

    return load_volatility_data('coin')