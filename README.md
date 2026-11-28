# Customer Churn Prediction

Predicts whether a telecom customer will churn (Yes/No) from tenure, billing, service and contract features, using **Logistic Regression**, **Random Forest** and **XGBoost**. Includes EDA, imbalance handling, hyperparameter tuning, SHAP explanations and a Streamlit app with a risk gauge, survival curves, a SHAP force plot and expected lifetime value.

**Dataset:** [Telco Customer Churn (blastchar, Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): about 7,043 customers, 21 columns, ~26% churn.

## Project structure

```
churn_project/
├── WA_Fn-UseC_-Telco-Customer-Churn.csv   <- you download this from Kaggle
├── churn_prediction.py    # EDA, training, tuning, evaluation, SHAP, saving
├── download_dataset.py    # optional: downloads the Kaggle CSV with kagglehub
├── predict.py             # predict_churn(), explain() (SHAP), survival_analysis()
├── app.py                 # Streamlit web app
├── requirements.txt
├── figures/               # created on run (all plots as PNG)
└── models/                # created on run (model, columns, preprocessing, results)
```

## How to run

```bash
# 1. (optional) virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. get the dataset (or put WA_Fn-UseC_-Telco-Customer-Churn.csv in this folder), then train
python download_dataset.py
python churn_prediction.py

# 4. launch the app
streamlit run app.py
```

In VS Code you can also open `churn_prediction.py` and run it cell by cell (each `# %%` is a cell).

Use the model from Python:

```python
from predict import predict_churn
predict_churn({...})   # -> {"churn_probability": 0.78, "risk_level": "High", "prediction": "Churn"}
```

## Method

| Step | What was done |
|---|---|
| Cleaning | `TotalCharges` text to numeric (11 blanks, tenure = 0, filled with 0); `Churn` mapped to 1/0; `customerID` dropped; duplicates removed |
| Service-quality signals | No complaints column exists, so `TechSupport`, `OnlineSecurity` and `Contract` are used |
| Encoding / scaling | One-hot (`drop_first=True`); `StandardScaler` on tenure, MonthlyCharges, TotalCharges for Logistic Regression only, fit on the training set to avoid leakage |
| Imbalance | `class_weight="balanced"` (LR, RF) and `scale_pos_weight` (XGBoost). A SMOTE version of LR is trained for comparison |
| Split | 80/20, `stratify=y`, `random_state=42` |
| Tuning | `RandomizedSearchCV`, 25 iterations, 5-fold stratified CV, scoring = F1 (RF and XGBoost) |
| Evaluation | Accuracy, precision, recall, F1, ROC-AUC, confusion matrices, combined ROC chart |
| Model choice | Highest **recall** among models with F1 >= 0.50 (see below) |
| Explainability | RF/XGBoost importances, LR coefficients, SHAP summary and bar plots (tuned XGBoost) |

### Why recall, and why class weights

- A **false negative** (a churner we miss) costs a whole customer; a **false positive** only costs a retention offer. So recall on the churn class is the priority metric.
- Always predicting "No churn" gives ~74% accuracy, so accuracy alone is misleading with this imbalance.
- Pure recall can be gamed by flagging everyone as churn, so the selection rule also requires F1 >= 0.50.
- Class weights were preferred over SMOTE because they add no synthetic rows, so nothing synthetic can leak into cross-validation folds.

### Risk levels

Churn probability < 0.25 = **Low**, 0.25 to 0.50 = **Medium**, 0.50 to 0.75 = **High**, >= 0.75 = **Extreme** (edit `RISK_BANDS` in `predict.py`). Because class weighting inflates probabilities, treat these as ranking bands rather than calibrated probabilities.

## The Streamlit app

- Pick the prediction model (Logistic Regression, Random Forest or XGBoost) in the sidebar. It defaults to the best model from training.
- Enter customer details with checkboxes, dropdowns and number fields, then press **Predict**.
- Output: cumulative hazard curve, risk gauge, survival curve, the churn probability with its risk level, expected lifetime value, and a SHAP force plot of what pushes this customer's risk up or down.
- **Survival curves and lifetime value** come from an extra Cox proportional-hazards model (`lifelines`) trained in step 12b. It is separate from the three classifiers. Lifetime value = monthly charges x expected remaining months (up to month 72).

## Results

Running `python churn_prediction.py` writes the real numbers to `models/model_comparison.csv` and `models/best_model_info.json`, and prints the comparison table. Paste your own table here:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | _fill in_ | | | | |
| Random Forest (tuned) | _fill in_ | | | | |
| XGBoost (tuned) | _fill in_ | | | | |

**Best model:** _fill in from the console output_

Typical findings on this dataset (confirm against your own SHAP plots in `figures/`):

- Month-to-month contracts and short tenure are the strongest churn drivers.
- Fiber optic internet and electronic-check payment are associated with higher churn.
- Customers with TechSupport, OnlineSecurity and long-term contracts churn far less.
- Higher monthly charges push churn risk up.

## Limitations and ideas

- Single dataset, single split; no external validation.
- Features are a snapshot, so there is no customer behaviour over time.
- Next steps: probability calibration, threshold tuning by retention cost, cross-validated final comparison, cost-benefit analysis of retention offers.
