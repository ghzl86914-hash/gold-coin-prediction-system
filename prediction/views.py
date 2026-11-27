import pandas as pd
import numpy as np

from pathlib import Path

from django.shortcuts import render

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from .data_utils import (
    load_gold_data,
    load_coin_data,
    build_next_features,
    build_next_coin_features,
    load_gold_volatility,
    load_coin_volatility,
)

from .model_utils import (
    load_gold_model,
    load_coin_model,
)


# =====================================
# 1. Define Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

GOLD_EVALUATION_PATH = (
    BASE_DIR
    / "evaluation"
    / "gold_walk_forward_predictions.xlsx"
)

COIN_EVALUATION_PATH = (
    BASE_DIR
    / "evaluation"
    / "coin_walk_forward_predictions.xlsx"
)


# =====================================
# 2. Build Historical Chart Data
# =====================================

def build_chart_data(df):

    chart_df = df[['Date', 'Close']].copy()

    chart_df['Date'] = pd.to_datetime(
        chart_df['Date'],
        errors='coerce'
    )

    chart_df['Close'] = pd.to_numeric(
        chart_df['Close'],
        errors='coerce'
    )

    chart_df = chart_df.dropna()

    return {
        'labels': chart_df['Date'].dt.strftime(
            '%Y/%m/%d'
        ).tolist(),

        'prices': chart_df['Close'].round().astype(int).tolist(),
    }


# =====================================
# 3. Calculate Average Metrics Across Folds
# =====================================

def calculate_fold_metrics(evaluation_df, prediction_column):

    fold_results = []

    for fold_number, fold_df in evaluation_df.groupby('Fold'):

        actual = fold_df['Actual'].to_numpy(dtype=float)

        predicted = fold_df[prediction_column].to_numpy(dtype=float)

        valid = (
            np.isfinite(actual)
            & np.isfinite(predicted)
        )

        actual = actual[valid]
        predicted = predicted[valid]

        if len(actual) == 0:
            continue

        mae = mean_absolute_error(
            actual,
            predicted
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        )

        non_zero = actual != 0

        if non_zero.any():

            mape = np.mean(
                np.abs(
                    (actual[non_zero] - predicted[non_zero])
                    / actual[non_zero]
                )
            ) * 100

        else:

            mape = np.nan

        if len(actual) >= 2 and np.var(actual) > 0:

            r2 = r2_score(
                actual,
                predicted
            )

        else:

            r2 = np.nan

        fold_results.append({
            'fold': fold_number,
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'r2': r2,
        })

    if not fold_results:

        raise ValueError(
            f"No valid folds found for column: {prediction_column}"
        )

    metrics_df = pd.DataFrame(fold_results)

    return {
        'mae': f"{metrics_df['mae'].mean():,.0f}",
        'rmse': f"{metrics_df['rmse'].mean():,.0f}",
        'mape': f"{metrics_df['mape'].mean():.2f}%",
        'r2': f"{metrics_df['r2'].mean():.4f}",
    }


# =====================================
# 4. Load Walk-Forward Evaluation Data
# =====================================

def load_evaluation_data(file_path):

    evaluation_df = pd.read_excel(file_path)

    required_columns = [
        'Date',
        'Actual',
        'Predicted',
        'Baseline',
        'Fold'
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in evaluation_df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing evaluation columns: {missing_columns}"
        )

    evaluation_df['Date'] = pd.to_datetime(
        evaluation_df['Date'],
        errors='coerce'
    )

    for column in [
        'Actual',
        'Predicted',
        'Baseline',
        'Fold'
    ]:

        evaluation_df[column] = pd.to_numeric(
            evaluation_df[column],
            errors='coerce'
        )

    evaluation_df = evaluation_df.dropna(
        subset=[
            'Date',
            'Actual',
            'Predicted',
            'Baseline',
            'Fold'
        ]
    )

    evaluation_df = evaluation_df.sort_values(
        ['Date', 'Fold']
    )

    return evaluation_df


# =====================================
# 5. Build Evaluation Chart Data
# =====================================

def build_evaluation_chart_data(df):

    return {

        'labels': df['Date'].dt.strftime(
            '%Y/%m/%d'
        ).tolist(),

        'actual': df['Actual'].round().astype(int).tolist(),

        'predicted': df['Predicted'].round().astype(int).tolist(),

        'baseline': df['Baseline'].round().astype(int).tolist(),

    }


# =====================================
# 6. Build Complete Evaluation
# =====================================

def build_asset_evaluation(file_path):

    evaluation_df = load_evaluation_data(file_path)

    model_metrics = calculate_fold_metrics(
        evaluation_df,
        'Predicted'
    )

    baseline_metrics = calculate_fold_metrics(
        evaluation_df,
        'Baseline'
    )

    chart_data = build_evaluation_chart_data(
        evaluation_df
    )

    return {

        'chart': chart_data,

        'model_metrics': model_metrics,

        'baseline_metrics': baseline_metrics,

        'record_count': len(evaluation_df),

        'first_date': evaluation_df['Date'].iloc[0],

        'last_date': evaluation_df['Date'].iloc[-1],

    }


# =====================================
# 7. Home Dashboard
# =====================================

def home(request):

    # =====================================
    # Gold Prediction
    # =====================================

    gold_df = load_gold_data()

    gold_model, gold_features = load_gold_model()

    gold_X = build_next_features(
        gold_df,
        gold_features
    )

    predicted_gold_price = gold_model.predict(gold_X)[0]

    last_gold_price = gold_df['Close'].iloc[-1]


    # =====================================
    # Coin Prediction
    # =====================================

    coin_df = load_coin_data()

    coin_model, coin_features = load_coin_model()

    coin_X = build_next_coin_features(
        coin_df,
        coin_features
    )

    predicted_coin_price = coin_model.predict(coin_X)[0]

    last_coin_price = coin_df['Close'].iloc[-1]


    # =====================================
    # Gold Volatility
    # =====================================

    gold_volatility_df = load_gold_volatility()

    latest_gold_volatility = gold_volatility_df.iloc[-1]

    gold_volatility = latest_gold_volatility['Volatility_7']

    gold_market_status = latest_gold_volatility['Market_Status']


    # =====================================
    # Coin Volatility
    # =====================================

    coin_volatility_df = load_coin_volatility()

    latest_coin_volatility = coin_volatility_df.iloc[-1]

    coin_volatility = latest_coin_volatility['Volatility_7']

    coin_market_status = latest_coin_volatility['Market_Status']


    # =====================================
    # Historical Price Charts
    # =====================================

    gold_chart_data = build_chart_data(gold_df)

    coin_chart_data = build_chart_data(coin_df)


    # =====================================
    # Walk-Forward Evaluation
    # =====================================

    gold_evaluation = build_asset_evaluation(
        GOLD_EVALUATION_PATH
    )

    coin_evaluation = build_asset_evaluation(
        COIN_EVALUATION_PATH
    )


    # =====================================
    # Context
    # =====================================

    context = {

        # Gold Prediction

        'predicted_price': f"{round(float(predicted_gold_price)):,}",

        'last_actual_price': f"{round(float(last_gold_price)):,}",

        'last_date': gold_df['Date'].iloc[-1],


        # Coin Prediction

        'predicted_coin_price': f"{round(float(predicted_coin_price)):,}",

        'last_coin_price': f"{round(float(last_coin_price)):,}",

        'coin_last_date': coin_df['Date'].iloc[-1],


        # Gold Volatility

        'gold_volatility': f"{float(gold_volatility):.3f}",

        'gold_market_status': gold_market_status,


        # Coin Volatility

        'coin_volatility': f"{float(coin_volatility):.3f}",

        'coin_market_status': coin_market_status,


        # Historical Charts

        'gold_chart_data': gold_chart_data,

        'coin_chart_data': coin_chart_data,


        # Gold Evaluation

        'gold_evaluation_chart': gold_evaluation['chart'],

        'gold_model_metrics': gold_evaluation['model_metrics'],

        'gold_baseline_metrics': gold_evaluation['baseline_metrics'],

        'gold_evaluation_count': gold_evaluation['record_count'],

        'gold_evaluation_first_date': gold_evaluation['first_date'],

        'gold_evaluation_last_date': gold_evaluation['last_date'],


        # Coin Evaluation

        'coin_evaluation_chart': coin_evaluation['chart'],

        'coin_model_metrics': coin_evaluation['model_metrics'],

        'coin_baseline_metrics': coin_evaluation['baseline_metrics'],

        'coin_evaluation_count': coin_evaluation['record_count'],

        'coin_evaluation_first_date': coin_evaluation['first_date'],

        'coin_evaluation_last_date': coin_evaluation['last_date'],

    }


    return render(
        request,
        'prediction/home.html',
        context
    )
