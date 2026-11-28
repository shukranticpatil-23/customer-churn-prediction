"""
app.py - Streamlit front end for the churn project.
Run:  streamlit run app.py   (after running churn_prediction.py once to create ./models)
"""
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.patches import Circle, Wedge

from predict import (MODEL_FILES, RISK_BANDS, default_model, explain,
                     load_artifacts, predict_churn, survival_analysis)

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
AUTHOR = "Your Name"  # <- put your own name here
st.markdown("<h1 style='text-align:center'>Customer Churn Prediction</h1>", unsafe_allow_html=True)
st.markdown(f"<p style='text-align:center'><b>Author: {AUTHOR}</b></p>", unsafe_allow_html=True)

try:
    load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run `python churn_prediction.py` first to train and save the models.")
    st.stop()

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Model")
models = list(MODEL_FILES)
model_name = st.sidebar.selectbox("Prediction model", models, index=models.index(default_model()))
st.sidebar.caption(f"Best model from training: {default_model()}")
st.sidebar.caption("Risk bands: Low < {:.0%}, Medium < {:.0%}, High < {:.0%}, Extreme above.".format(*RISK_BANDS))

# ---------------------------------------------------------------- inputs
c1, c2, c3, c4 = st.columns(4)
gender = c1.selectbox("Gender", ["Female", "Male"])
internet = c2.selectbox("Internet", ["Fiber optic", "DSL", "No"])
contract = c3.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
payment = c4.selectbox("Payment", ["Electronic check", "Mailed check",
                                   "Bank transfer (automatic)", "Credit card (automatic)"])

no_net = internet == "No"
k = st.columns(6)
senior = k[0].checkbox("Senior citizen")
partner = k[1].checkbox("Has partner")
dependents = k[2].checkbox("Has dependents")
paperless = k[3].checkbox("Paperless billing")
phone = k[4].checkbox("Phone service", value=True)
multi = k[5].checkbox("Multiple lines", disabled=not phone)
k = st.columns(6)
security = k[0].checkbox("Online security", disabled=no_net)
backup = k[1].checkbox("Online backup", disabled=no_net)
protection = k[2].checkbox("Device protection", disabled=no_net)
support = k[3].checkbox("Tech support", disabled=no_net)
tv = k[4].checkbox("Streaming TV", disabled=no_net)
movies = k[5].checkbox("Streaming movies", disabled=no_net)

n1, n2 = st.columns(2)
monthly = n1.number_input("Monthly charges ($)", min_value=18.0, max_value=120.0, value=70.0, step=0.5)
tenure = n2.number_input("Tenure (months)", min_value=0, max_value=72, value=12, step=1)


def yn(flag, na=None):
    """Checkbox -> dataset value. `na` is the 'not applicable' label."""
    if na is not None:
        return na
    return "Yes" if flag else "No"


customer = {
    "gender": gender, "SeniorCitizen": int(senior),
    "Partner": yn(partner), "Dependents": yn(dependents),
    "tenure": int(tenure), "PhoneService": yn(phone),
    "MultipleLines": yn(multi, "No phone service" if not phone else None),
    "InternetService": internet,
    "OnlineSecurity": yn(security, "No internet service" if no_net else None),
    "OnlineBackup": yn(backup, "No internet service" if no_net else None),
    "DeviceProtection": yn(protection, "No internet service" if no_net else None),
    "TechSupport": yn(support, "No internet service" if no_net else None),
    "StreamingTV": yn(tv, "No internet service" if no_net else None),
    "StreamingMovies": yn(movies, "No internet service" if no_net else None),
    "Contract": contract, "PaperlessBilling": yn(paperless), "PaymentMethod": payment,
    "MonthlyCharges": float(monthly), "TotalCharges": float(tenure) * float(monthly),
}


# ---------------------------------------------------------------- plots
def gauge_figure(prob):
    """Half-circle gauge with Low / Medium / High / Extreme zones and a needle."""
    zones = [(0.00, 0.25, "LOW", "#7fb77e"), (0.25, 0.50, "MEDIUM", "#7ba7d9"),
             (0.50, 0.75, "HIGH", "#f2d76b"), (0.75, 1.00, "EXTREME", "#ef8f8f")]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for lo, hi, label, color in zones:
        ax.add_patch(Wedge((0, 0), 1, 180 - hi * 180, 180 - lo * 180, width=0.3,
                           facecolor=color, edgecolor="white"))
        mid = np.radians(180 - (lo + hi) / 2 * 180)
        ax.text(0.85 * np.cos(mid), 0.85 * np.sin(mid), label, ha="center", va="center",
                fontsize=8, fontweight="bold", rotation=np.degrees(mid) - 90)
    angle = np.radians(180 - prob * 180)
    ax.annotate("", xy=(0.7 * np.cos(angle), 0.7 * np.sin(angle)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=3, color="black"))
    ax.add_patch(Circle((0, 0), 0.05, color="black"))
    ax.text(0, -0.18, f"Churn probability {prob:.2f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.3, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


def curve_figure(x, y, title, ylabel, tenure_now, line_label):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(x, y, color="red", lw=1.2, label=line_label)
    ax.axvline(tenure_now, color="blue", ls="--", lw=1, label="Current position")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    return fig


# ---------------------------------------------------------------- predict
if st.button("Predict", type="primary", use_container_width=True):
    result = predict_churn(customer, model_name)
    prob = result["churn_probability"]
    surv = survival_analysis(customer)

    left, mid, right = st.columns(3)
    if surv is not None:
        left.pyplot(curve_figure(surv["times"], surv["cum_hazard"], "Cumulative Hazard Over Time",
                                 "Cumulative hazard", surv["tenure"], "Hazard"))
    mid.pyplot(gauge_figure(prob))
    if surv is not None:
        right.pyplot(curve_figure(surv["times"], surv["survival"], "Survival Probability Over Time",
                                  "Survival probability", surv["tenure"], "Survival Function"))

    summary = f"Churn probability is {prob:.2f} ({result['risk_level']} risk, {model_name})"
    if surv is not None:
        summary += f" and Expected Life Time Value is ${surv['lifetime_value']:,.0f}"
    st.markdown(f"<div style='text-align:center; font-size:1.1rem'>{summary}</div>",
                unsafe_allow_html=True)
    if surv is not None:
        st.caption(f"Lifetime value = monthly charges x expected remaining months "
                   f"({surv['remaining_months']:.1f}), up to month 72, from a Cox survival model.")

    st.subheader("What is driving this prediction (SHAP)")
    try:
        import shap
        exp = explain(customer, model_name)
        shap.force_plot(exp["base"], exp["values"], exp["row"].iloc[0], matplotlib=True,
                        show=False, link=exp["link"], figsize=(16, 3.5), text_rotation=15)
        st.pyplot(plt.gcf(), clear_figure=True)
        st.caption("Red pushes churn probability up, blue pushes it down.")
    except Exception as err:  # keep the rest of the page working if SHAP fails
        st.warning(f"SHAP explanation unavailable: {err}")
