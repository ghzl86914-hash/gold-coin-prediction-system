from pathlib import Path

import joblib
from django.conf import settings


# =====================================
# 1. Load Gold Model
# =====================================

def load_gold_model():

    model_path = (
        Path(settings.BASE_DIR)
        / 'ml_models'
        / 'final_gold_model.joblib'
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Gold model file not found: {model_path}"
        )

    model_data = joblib.load(model_path)

    model = model_data['model']
    features = model_data['features']

    return model, features


# =====================================
# 2. Load Coin Model
# =====================================

def load_coin_model():

    model_path = (
        Path(settings.BASE_DIR)
        / 'ml_models'
        / 'final_coin_model.joblib'
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Coin model file not found: {model_path}"
        )

    model_data = joblib.load(model_path)

    model = model_data['model']
    features = model_data['features']

    return model, features


# =====================================
# 3. Predict Gold Price
# =====================================

def predict_gold_price(input_data):

    model, _ = load_gold_model()

    prediction = model.predict(input_data)

    return float(prediction[0])


# =====================================
# 4. Predict Coin Price
# =====================================

def predict_coin_price(input_data):

    model, _ = load_coin_model()

    prediction = model.predict(input_data)

    return float(prediction[0])