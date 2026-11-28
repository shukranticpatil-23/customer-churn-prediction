# %% [markdown]
# # Customer Churn Prediction (Telco dataset)
# Logistic Regression vs Random Forest vs XGBoost.
# Run top to bottom (`python churn_prediction.py`) or cell by cell in VS Code
# (each `# %%` marker is a runnable cell with the Jupyter extension).

# %% Imports & settings
import json
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

RANDOM_STATE = 42
DATA_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FIG_DIR, MODEL_DIR = "figures", "models"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def show(name):
    """Save the current figure to figures/ and display it."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.show()


# %% STEP 1 - Load the data
# Look at shape, dtypes, missing values and the churn rate.
# Load from the local CSV if it is in this folder; otherwise download it from Kaggle with
# kagglehub (may ask you to log in to Kaggle).
if not os.path.exists(DATA_PATH):
    try:
        import kagglehub
        path = kagglehub.dataset_download("blastchar/telco-customer-churn")
        print("Path to dataset files:", path)
        DATA_PATH = os.path.join(path, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    except Exception as err:
        raise FileNotFoundError(
            f"'{DATA_PATH}' not found and the Kaggle download failed ({err}).\n"
            "Download it from https://www.kaggle.com/datasets/blastchar/telco-customer-churn "
            "and put the CSV in the same folder as this script.")
df = pd.read_csv(DATA_PATH)
print("First 5 records:\n", df.head())

print("Shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values (NaN):\n", df.isnull().sum())

# TotalCharges is text, so its blanks are " " strings, not NaN - isnull() misses them.
blank_total = (df["TotalCharges"].astype(str).str.strip() == "").sum()
print(f"\nBlank TotalCharges values hidden as text: {blank_total}")

print("\nChurn counts:\n", df["Churn"].value_counts())
print("\nChurn rate: {:.1%}".format((df["Churn"] == "Yes").mean()))

# %% STEP 2 - Exploratory Data Analysis
# Light-cleaned copy just for plotting (the real cleaning is in Step 3).
eda = df.copy()
eda["TotalCharges"] = pd.to_numeric(eda["TotalCharges"], errors="coerce").fillna(0)
eda["Churn_flag"] = (eda["Churn"] == "Yes").astype(int)
palette = {"No": "#4C72B0", "Yes": "#DD5555"}

# 2a. Churn count
plt.figure(figsize=(5, 4))
ax = sns.countplot(data=eda, x="Churn", palette=palette)
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.title("Churn count (imbalanced: ~26% churn)")
show("01_churn_count")

# 2b. Churn vs tenure: distribution + churn rate by tenure band
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(data=eda, x="tenure", hue="Churn", multiple="stack", bins=36,
             palette=palette, ax=axes[0])
axes[0].set_title("Tenure distribution by churn")
bands = pd.cut(eda["tenure"], [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
eda.groupby(bands)["Churn_flag"].mean().plot(kind="bar", color="#DD5555", ax=axes[1])
axes[1].set_title("Churn rate by tenure (months)")
axes[1].set_ylabel("Churn rate")
axes[1].tick_params(axis="x", rotation=0)
show("02_churn_vs_tenure")

# 2c/2e. Churn vs Contract and InternetService: counts + churn rate
for col, num in [("Contract", "03"), ("InternetService", "05")]:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.countplot(data=eda, x=col, hue="Churn", palette=palette, ax=axes[0])
    axes[0].set_title(f"Churn count by {col}")
    eda.groupby(col)["Churn_flag"].mean().plot(kind="bar", color="#DD5555", ax=axes[1])
    axes[1].set_title(f"Churn rate by {col}")
    axes[1].set_ylabel("Churn rate")
    axes[1].tick_params(axis="x", rotation=0)
    show(f"{num}_churn_vs_{col.lower()}")

# 2d. Churn vs MonthlyCharges
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.kdeplot(data=eda, x="MonthlyCharges", hue="Churn", fill=True, common_norm=False,
            palette=palette, ax=axes[0])
axes[0].set_title("MonthlyCharges density by churn")
sns.boxplot(data=eda, x="Churn", y="MonthlyCharges", palette=palette, ax=axes[1])
axes[1].set_title("MonthlyCharges by churn")
show("04_churn_vs_monthlycharges")

# 2f. Correlation heatmap (numeric columns + churn)
num_corr = eda[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn_flag"]].corr()
plt.figure(figsize=(6, 5))
sns.heatmap(num_corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation heatmap (numeric features)")
show("06_correlation_heatmap")

# %% STEP 3 - Clean the data
df_clean = df.copy()

# TotalCharges: text -> number; blanks (new customers, tenure = 0) become NaN -> 0
df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce").fillna(0)

# Churn: Yes/No -> 1/0
df_clean["Churn"] = df_clean["Churn"].map({"Yes": 1, "No": 0})

# customerID is just an identifier with no predictive value
df_clean = df_clean.drop(columns="customerID")

# Remove duplicate rows (checked after dropping the ID)
n_dup = df_clean.duplicated().sum()
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
print(f"Removed {n_dup} duplicate rows -> shape {df_clean.shape}")
print("Remaining missing values:", int(df_clean.isnull().sum().sum()))

# Service-quality signals (this dataset has no complaints column):
# TechSupport, OnlineSecurity and Contract are kept as features and analysed in Step 11.

# %% STEP 4 - Encode categorical columns
# One-hot encoding (drop_first=True avoids redundant columns). Scaling comes after the split.
y = df_clean["Churn"]
X_raw = df_clean.drop(columns="Churn")
cat_cols = X_raw.select_dtypes(exclude="number").columns.tolist()
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

X = pd.get_dummies(X_raw, columns=cat_cols, drop_first=True).astype(float)
print("Encoded feature matrix:", X.shape)

# Extra correlation view: which encoded features correlate most with churn?
corr_with_churn = X.assign(Churn=y).corr()["Churn"].drop("Churn").sort_values()
top = pd.concat([corr_with_churn.head(8), corr_with_churn.tail(8)])
plt.figure(figsize=(8, 6))
top.plot(kind="barh", color=["#4C72B0" if v < 0 else "#DD5555" for v in top])
plt.title("Top feature correlations with churn")
show("07_top_correlations_with_churn")

# %% STEP 5 - Class imbalance
# Only ~26% of customers churn, so a model can score ~74% accuracy by predicting "No" for everyone.
# We use class weights (class_weight="balanced" / scale_pos_weight): errors on churners are
# penalised more, so the model pays attention to the minority class. Unlike SMOTE it creates no
# synthetic rows, so there is no risk of leaking synthetic data into validation folds.
# A SMOTE variant of Logistic Regression is also trained in Step 7 for comparison.
neg, pos = (y == 0).sum(), (y == 1).sum()
scale_pos_weight = neg / pos
print(f"Class counts: No={neg}, Yes={pos} -> scale_pos_weight={scale_pos_weight:.2f}")

# %% STEP 6 - Train / test split (80/20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print("Train:", X_train.shape, "Test:", X_test.shape)
print("Churn rate train/test: {:.3f} / {:.3f}".format(y_train.mean(), y_test.mean()))

# Scale numeric columns for Logistic Regression only (trees do not need it).
# The scaler is fit on TRAIN data only to avoid data leakage.
scaler = StandardScaler().fit(X_train[num_cols])
X_train_s, X_test_s = X_train.copy(), X_test.copy()
X_train_s[num_cols] = scaler.transform(X_train[num_cols])
X_test_s[num_cols] = scaler.transform(X_test[num_cols])

# %% STEP 7 - Train the three models (baseline)
lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                            random_state=RANDOM_STATE, n_jobs=-1)
xgb = XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=4,
                    scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                    random_state=RANDOM_STATE, n_jobs=-1)

lr.fit(X_train_s, y_train)
rf.fit(X_train, y_train)
xgb.fit(X_train, y_train)

# Comparison only: Logistic Regression trained on SMOTE-oversampled training data
X_sm, y_sm = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train_s, y_train)
lr_smote = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(X_sm, y_sm)
print("Baseline models trained.")

# %% STEP 8 - Hyperparameter tuning (RandomizedSearchCV)
# Scoring = F1 on the churn class: balances catching churners (recall) and false alarms (precision).
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

rf_params = {
    "n_estimators": randint(200, 600),
    "max_depth": [None, 6, 10, 15, 20],
    "min_samples_split": randint(2, 20),
    "min_samples_leaf": randint(1, 10),
    "max_features": ["sqrt", "log2", 0.3],
}
xgb_params = {
    "n_estimators": randint(150, 500),
    "max_depth": randint(3, 8),
    "learning_rate": uniform(0.01, 0.15),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.6, 0.4),
    "min_child_weight": randint(1, 8),
    "gamma": uniform(0, 0.5),
    "reg_lambda": uniform(0.5, 3),
}

rf_search = RandomizedSearchCV(
    RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    rf_params, n_iter=25, scoring="f1", cv=cv, random_state=RANDOM_STATE, n_jobs=-1, verbose=1)
xgb_search = RandomizedSearchCV(
    XGBClassifier(scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                  random_state=RANDOM_STATE, n_jobs=-1),
    xgb_params, n_iter=25, scoring="f1", cv=cv, random_state=RANDOM_STATE, n_jobs=-1, verbose=1)

rf_search.fit(X_train, y_train)
xgb_search.fit(X_train, y_train)
rf_best, xgb_best = rf_search.best_estimator_, xgb_search.best_estimator_

print("Best RF params :", rf_search.best_params_, "| CV F1 = %.3f" % rf_search.best_score_)
print("Best XGB params:", xgb_search.best_params_, "| CV F1 = %.3f" % xgb_search.best_score_)

# %% STEP 9 - Evaluation
# registry: name -> (fitted model, matching test matrix)
registry = {
    "Logistic Regression": (lr, X_test_s),
    "Logistic Regression (SMOTE)": (lr_smote, X_test_s),
    "Random Forest": (rf, X_test),
    "Random Forest (tuned)": (rf_best, X_test),
    "XGBoost": (xgb, X_test),
    "XGBoost (tuned)": (xgb_best, X_test),
}

rows, probs, preds = [], {}, {}
for name, (model, Xte) in registry.items():
    prob = model.predict_proba(Xte)[:, 1]
    pred = (prob >= 0.5).astype(int)
    probs[name], preds[name] = prob, pred
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, prob),
    })
results = pd.DataFrame(rows).set_index("Model")

main_models = ["Logistic Regression", "Random Forest (tuned)", "XGBoost (tuned)"]

# Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, name in zip(axes, main_models):
    cm = confusion_matrix(y_test, preds[name])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No churn", "Churn"], yticklabels=["No churn", "Churn"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
show("08_confusion_matrices")

# ROC curves on one chart
plt.figure(figsize=(7, 6))
for name in main_models:
    fpr, tpr, _ = roc_curve(y_test, probs[name])
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {results.loc[name, 'ROC-AUC']:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random guess")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate (recall)")
plt.title("ROC curves")
plt.legend(loc="lower right")
show("09_roc_curves")

# %% STEP 10 - Comparison table and best model
# Recall matters most for churn: missing a churner (false negative) loses a customer,
# while a false alarm only costs a retention offer. To stop a model from "winning" by
# flagging everyone as churn, we only consider models with F1 >= 0.50, then pick highest recall.
print(results.round(3).sort_values("Recall", ascending=False))

eligible = results[results["F1"] >= 0.50]
best_name = eligible["Recall"].idxmax()
best_model, best_X_test = registry[best_name]
print(f"\nBest model: {best_name}")
print(results.loc[best_name].round(3).to_string())
print("\nClassification report:\n",
      classification_report(y_test, preds[best_name], target_names=["No churn", "Churn"]))

# %% STEP 11 - Feature importance and SHAP
# (a) Built-in importances: Random Forest and XGBoost
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, (title, model) in zip(axes, [("Random Forest (tuned)", rf_best), ("XGBoost (tuned)", xgb_best)]):
    imp = pd.Series(model.feature_importances_, index=X.columns).nlargest(15).sort_values()
    imp.plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_title(f"Top 15 features - {title}")
show("10_feature_importance")

# (b) Logistic Regression coefficients: sign shows direction (scaled numerics are comparable)
coef = pd.Series(lr.coef_[0], index=X.columns).sort_values()
coef_top = pd.concat([coef.head(10), coef.tail(10)])
plt.figure(figsize=(8, 6))
coef_top.plot(kind="barh", color=["#4C72B0" if v < 0 else "#DD5555" for v in coef_top])
plt.title("Logistic Regression coefficients (red = raises churn risk)")
show("11_logreg_coefficients")

# (c) SHAP values on the tuned XGBoost (TreeExplainer is exact and fast for trees)
explainer = shap.TreeExplainer(xgb_best)
shap_values = explainer.shap_values(X_test)

plt.figure()
shap.summary_plot(shap_values, X_test, show=False, max_display=15)
show("12_shap_summary")

plt.figure()
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False, max_display=15)
show("13_shap_bar")

# How to read it: each dot is a customer; red = high feature value, blue = low.
# Dots to the right push churn probability UP. Typical drivers: month-to-month Contract,
# short tenure, Fiber optic internet, no TechSupport / OnlineSecurity, electronic-check payment.

# %% STEP 12 - Save the best model and the column order
joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.joblib"))
joblib.dump(list(X.columns), os.path.join(MODEL_DIR, "model_columns.joblib"))
joblib.dump({
    "model_name": best_name,
    "needs_scaling": best_name.startswith("Logistic Regression"),
    "scaler": scaler,
    "numeric_cols": num_cols,
}, os.path.join(MODEL_DIR, "preprocessing.joblib"))

results.round(4).to_csv(os.path.join(MODEL_DIR, "model_comparison.csv"))
with open(os.path.join(MODEL_DIR, "best_model_info.json"), "w") as f:
    json.dump({"best_model": best_name, **results.loc[best_name].round(4).to_dict()}, f, indent=2)
print(f"Saved '{best_name}' and column order to ./{MODEL_DIR}/")

# Also save all three models so the Streamlit app can switch between them
joblib.dump(lr, os.path.join(MODEL_DIR, "logistic_regression.joblib"))
joblib.dump(rf_best, os.path.join(MODEL_DIR, "random_forest.joblib"))
joblib.dump(xgb_best, os.path.join(MODEL_DIR, "xgboost.joblib"))
# Small background sample, needed by SHAP's LinearExplainer (Logistic Regression)
joblib.dump(X_train.sample(200, random_state=RANDOM_STATE), os.path.join(MODEL_DIR, "background.joblib"))

# %% STEP 12b - Survival model (extra, powers the hazard/survival curves and lifetime value)
# A Cox proportional-hazards model answers "how long will this customer stay?" instead of
# just "will they churn?". tenure = duration, Churn = event. Dropped: TotalCharges (almost
# a function of tenure) and "No internet/phone service" dummies (duplicates of
# InternetService_No / PhoneService), which would make the model collinear.
cox_cols = [c for c in X.columns
            if c not in ("tenure", "TotalCharges")
            and "No internet service" not in c and "No phone service" not in c]
cox_df = X_train[cox_cols].copy()
cox_df["tenure"] = X_train["tenure"].clip(lower=1)
cox_df["Churn"] = y_train
cph = CoxPHFitter(penalizer=0.1).fit(cox_df, duration_col="tenure", event_col="Churn")
joblib.dump({"cph": cph, "columns": cox_cols}, os.path.join(MODEL_DIR, "survival.joblib"))
print("Cox model concordance index:", round(cph.concordance_index_, 3))

# %% STEP 13 - predict_churn() demo (function lives in predict.py)
from predict import predict_churn  # noqa: E402

example_customer = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5,
    # "TotalCharges" is optional - estimated as tenure * MonthlyCharges when omitted
}
print("High-risk example:", predict_churn(example_customer))

loyal_customer = {**example_customer, "tenure": 60, "Contract": "Two year",
                  "InternetService": "DSL", "OnlineSecurity": "Yes", "TechSupport": "Yes",
                  "StreamingTV": "No", "StreamingMovies": "No", "Partner": "Yes",
                  "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 55.0}
print("Low-risk example :", predict_churn(loyal_customer))

# Compare the three models on the same customer
for m in ["Logistic Regression", "Random Forest", "XGBoost"]:
    print(f"{m:20s}", predict_churn(example_customer, m))

# Step 14: launch the web app with  ->  streamlit run app.py
