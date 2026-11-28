"""
download_dataset.py
Downloads the Telco Customer Churn dataset from Kaggle with kagglehub and copies the CSV
into this folder, so churn_prediction.py can find it.
Run:  python download_dataset.py
"""
import os
import shutil

import kagglehub

# Download latest version
path = kagglehub.dataset_download("blastchar/telco-customer-churn")
print("Path to dataset files:", path)

FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), FILE)
shutil.copy(os.path.join(path, FILE), dest)
print("Copied dataset to:", dest)
