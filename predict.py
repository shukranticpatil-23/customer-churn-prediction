"""
predict.py
----------
Loads the saved artifacts and exposes:
  predict_churn(customer, model_name=None) -> probability + risk level
  explain(customer, model_name=None)       -> SHAP values for one customer
  survival_analysis(customer)              -> survival/hazard curves + lifetime value
Shared by churn_prediction.py (demo) and app.py (Streamlit).
"""
import functools
import os

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# Risk bands on churn probability (business-defined, adjust as needed)
RISK_BANDS = (0.25, 0.50, 0.75)
RISK_LABELS = ("Low", "Medium", "High", "Extreme")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
}
HORIZON_MONTHS = 72  # longest tenure in the dataset

CATEGORICAL_FIELDS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUMERIC_FIELDS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def _load(filename):
    return joblib.load(os.path.join(MODEL_DIR, filename))


@functools.lru_cache(maxsize=1)
def load_artifacts():
    """Column order and preprocessing info (raises FileNotFoundError if not trained yet)."""
    return _load("model_columns.joblib"), _load("preprocessing.joblib")


@functools.lru_cache(maxsize=3)
def load_model(model_name):
    return _load(MODEL_FILES[model_name])


def default_model() -> str:
    """The model that won the comparison in churn_prediction.py."""
    _, prep = load_artifacts()
    for key in MODEL_FILES:
        if prep["model_name"].startswith(key):
            return key
    return "XGBoost"


def risk_level(prob: float) -> str:
    return RISK_LABELS[sum(prob >= b for b in RISK_BANDS)]


def build_features(customer: dict) -> pd.DataFrame:
    """Raw customer dict -> one-row, unscaled feature frame in training column order."""
    columns, _ = load_artifacts()
    customer = dict(customer)
    if "TotalCharges" not in customer:
        customer["TotalCharges"] = customer.get("tenure", 0) * customer.get("MonthlyCharges", 0)

    missing = [f for f in CATEGORICAL_FIELDS + NUMERIC_FIELDS if f not in customer]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    row = pd.DataFrame([customer])[CATEGORICAL_FIELDS + NUMERIC_FIELDS]
    for col in NUMERIC_FIELDS:
        row[col] = pd.to_numeric(row[col])

    # Training used drop_first=True, so we encode every level and let reindex drop
    # the baseline dummies and fill absent ones with 0.
    row = pd.get_dummies(row, columns=CATEGORICAL_FIELDS)
    return row.reindex(columns=columns, fill_value=0).astype(float)


def _for_model(row: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Only Logistic Regression was trained on scaled numeric columns."""
    if model_name != "Logistic Regression":
        return row
    _, prep = load_artifacts()
    scaled = row.copy()
    scaled[prep["numeric_cols"]] = prep["scaler"].transform(row[prep["numeric_cols"]])
    return scaled


def predict_churn(customer: dict, model_name: str = None) -> dict:
    """
    customer: dict with the ORIGINAL dataset column names/values (TotalCharges optional).
    model_name: "Logistic Regression" | "Random Forest" | "XGBoost" (default: best model).
    Returns {"churn_probability", "risk_level", "prediction", "model"}.
    """
    model_name = model_name or default_model()
    row = _for_model(build_features(customer), model_name)
    prob = float(load_model(model_name).predict_proba(row)[0, 1])
    return {
        "churn_probability": round(prob, 4),
        "risk_level": risk_level(prob),
        "prediction": "Churn" if prob >= 0.5 else "No churn",
        "model": model_name,
    }


@functools.lru_cache(maxsize=3)
def _explainer(model_name):
    import shap  # imported lazily: only needed for explanations
    model = load_model(model_name)
    if model_name == "Logistic Regression":
        _, prep = load_artifacts()
        background = _load("background.joblib").copy()
        background[prep["numeric_cols"]] = prep["scaler"].transform(background[prep["numeric_cols"]])
        return shap.LinearExplainer(model, background)
    return shap.TreeExplainer(model)


def explain(customer: dict, model_name: str = None) -> dict:
    """
    SHAP explanation for one customer.
    Returns {"base", "values", "row", "link"} ready for shap.force_plot(..., matplotlib=True).
    `row` holds the unscaled feature values (for display).
    """
    model_name = model_name or default_model()
    row = build_features(customer)
    explainer = _explainer(model_name)
    sv = explainer.shap_values(_for_model(row, model_name))

    if isinstance(sv, list):          # older shap: one array per class
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # newer shap: (rows, features, classes)
        sv = sv[:, :, 1]

    base = np.asarray(explainer.expected_value).ravel()
    base = float(base[-1])
    # LR and XGBoost explain log-odds -> show probabilities with a logit link.
    # Random Forest already explains probabilities.
    link = "identity" if model_name == "Random Forest" else "logit"
    return {"base": base, "values": sv[0], "row": row, "link": link}


def has_survival_model() -> bool:
    return os.path.exists(os.path.join(MODEL_DIR, "survival.joblib"))


def survival_analysis(customer: dict):
    """
    Cox proportional-hazards curves for this customer.
    Returns dict with times, survival, cum_hazard, tenure, remaining_months and
    lifetime_value (= MonthlyCharges x expected remaining months, up to month 72),
    or None if the survival model has not been trained.
    """
    if not has_survival_model():
        return None
    art = _load("survival.joblib")
    cph, cols = art["cph"], art["columns"]
    row = build_features(customer)[cols]

    surv = cph.predict_survival_function(row).iloc[:, 0]
    haz = cph.predict_cumulative_hazard(row).iloc[:, 0]
    times, s_vals = surv.index.values.astype(float), surv.values

    tenure = float(customer["tenure"])
    s_now = float(np.interp(tenure, times, s_vals, left=1.0))
    grid = np.arange(tenure, HORIZON_MONTHS + 1, 1.0)
    if len(grid) < 2 or s_now <= 0:
        remaining = 0.0
    else:
        cond = np.interp(grid, times, s_vals, left=1.0) / s_now  # P(still here | stayed so far)
        remaining = float(((cond[:-1] + cond[1:]) / 2).sum())

    return {
        "times": times,
        "survival": s_vals,
        "cum_hazard": haz.values,
        "tenure": tenure,
        "remaining_months": remaining,
        "lifetime_value": remaining * float(customer["MonthlyCharges"]),
    }
