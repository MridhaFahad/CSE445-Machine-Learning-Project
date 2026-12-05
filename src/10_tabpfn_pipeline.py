# Source notebook: TabPFN_v2_Baldness_Fresh_Colab_FIXED.ipynb
# Project: From Tabular Data to Text: Comparing Machine Learning, BERT, and Lightweight LLMs for Baldness Prediction
# Generated companion script. Run in a compatible notebook/Colab environment.
# Notebook magics/shell commands are retained as comments; see the .ipynb for execution.

# ----------------------------------------------------------------------------
# # TabPFN v2 — Baldness Prediction
# ## Fresh Google Colab Notebook
# 
# This notebook is designed for a **fresh Google Colab runtime** and explicitly uses **TabPFN v2**.
# 
# Main choices:
# - 70/30 stratified train/test split
# - No manual scaling
# - No one-hot encoding
# - No SMOTE/oversampling
# - No hyperparameter tuning
# - TabPFN v2 selected explicitly with `ModelVersion.V2`
# - Categorical feature indices supplied to TabPFN
# - Accuracy, Precision, Recall, F1, ROC-AUC
# - Confusion matrix and ROC curve
# - Prediction CSV and metrics Excel output
# 
# **Important:** Run Cell 1 in a fresh runtime, then restart the runtime before Cell 2.


# %% Cell 2
# ============================================================
# CELL 1 — INSTALL
# ============================================================
# IMPORTANT:
# 1. Use a FRESH Google Colab runtime.
# 2. Run this cell.
# 3. After it finishes, choose:
#       Runtime -> Restart session
# 4. Then start from CELL 2.
#
# We pin NumPy and pandas to versions compatible with Colab
# instead of allowing pip to upgrade them to incompatible versions.
# ============================================================

# NOTEBOOK COMMAND: !python -m pip install -q --upgrade --force-reinstall \
    "numpy==2.2.6" \
    "pandas==2.2.3" \
    "scipy==1.15.3" \
    "scikit-learn==1.7.1"

# NOTEBOOK COMMAND: !python -m pip install -q --upgrade \
    "tabpfn" \
    "matplotlib" \
    "seaborn" \
    "openpyxl"


# %% Cell 3
# ============================================================
# CELL 2 — RESTART CHECK / CORE IMPORTS
# ============================================================

import sys
import time
import random
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve,
)

warnings.filterwarnings("ignore")

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Python:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("SciPy:", __import__("scipy").__version__)
print("Scikit-learn:", sklearn.__version__)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Selected device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# %% Cell 4
# ============================================================
# CELL 3 — IMPORT SEABORN AND TABPFN
# ============================================================

import seaborn as sns

from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

import tabpfn

print("Seaborn:", sns.__version__)
print("TabPFN:", tabpfn.__version__)
print("Seaborn import: OK")
print("TabPFN import: OK")


# %% Cell 5
# ============================================================
# CELL 4 — ENVIRONMENT COMPATIBILITY CHECK
# ============================================================

from packaging import version

print("Checking installed versions...")

assert version.parse(np.__version__) == version.parse("2.2.6"), \
    f"Unexpected NumPy version: {np.__version__}"

assert version.parse(pd.__version__) == version.parse("2.2.3"), \
    f"Unexpected pandas version: {pd.__version__}"

print("NumPy/pandas compatibility check: PASSED")
print("Environment is ready for the notebook.")


# %% Cell 6
# ============================================================
# CELL 5 — GOOGLE COLAB GPU CHECK
# ============================================================

if torch.cuda.is_available():
    print("GPU is available.")
    print("GPU name:", torch.cuda.get_device_name(0))

    try:
        print("GPU memory:",
              round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
              "GB")
    except Exception:
        pass
else:
    print("GPU is NOT available.")
    print("The notebook will use CPU.")

# ----------------------------------------------------------------------------
# ## Upload the dataset
# 
# Upload the CSV containing the baldness dataset.
# 
# The expected target column is:
# 
# `Baldness`
# 
# The notebook does not assume a particular filename.


# %% Cell 8
# ============================================================
# CELL 6 — UPLOAD DATASET
# ============================================================

from google.colab import files

uploaded = files.upload()

csv_files = [name for name in uploaded.keys() if name.lower().endswith(".csv")]

if len(csv_files) == 0:
    raise FileNotFoundError("No CSV file was uploaded.")

if len(csv_files) > 1:
    print("Multiple CSV files detected:")
    for i, name in enumerate(csv_files):
        print(f"{i}: {name}")
    FILE_NAME = csv_files[0]
    print(f"\nUsing the first CSV: {FILE_NAME}")
else:
    FILE_NAME = csv_files[0]

print("Selected file:", FILE_NAME)


# %% Cell 9
# ============================================================
# CELL 7 — LOAD DATA
# ============================================================

df = pd.read_csv(FILE_NAME)

print("Dataset shape:", df.shape)
display(df.head())

print("\nColumn names:")
for i, col in enumerate(df.columns):
    print(f"{i}: {col}")


# %% Cell 10
# ============================================================
# CELL 8 — BASIC DATA INSPECTION
# ============================================================

print("Data types:")
display(df.dtypes)

print("\nMissing values:")
display(df.isnull().sum().sort_values(ascending=False))

print("\nDuplicate rows:", df.duplicated().sum())


# %% Cell 11
# ============================================================
# CELL 9 — TARGET SETUP
# ============================================================

TARGET = "Baldness"

if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' was not found.\n"
        f"Available columns: {list(df.columns)}"
    )

# Remove rows where the target itself is missing.
before = len(df)
df = df.dropna(subset=[TARGET]).copy()
after = len(df)

print("Rows before removing missing target:", before)
print("Rows after removing missing target:", after)
print("Rows removed:", before - after)

print("\nTarget values:")
print(df[TARGET].value_counts(dropna=False))


# %% Cell 12
# ============================================================
# CELL 10 — BINARY TARGET ENCODING
# ============================================================
# TabPFN classification expects class labels.
# This section handles common binary target formats automatically.

y_raw = df[TARGET].copy()

unique_values = list(pd.unique(y_raw))

if len(unique_values) != 2:
    raise ValueError(
        f"Expected a binary target, but found {len(unique_values)} "
        f"unique values: {unique_values}"
    )

# If already numeric 0/1, preserve it.
if set(unique_values).issubset({0, 1}):
    y = y_raw.astype(int)
    target_mapping = {0: 0, 1: 1}

else:
    # Stable deterministic mapping.
    # Sort by string representation so results are reproducible.
    ordered_values = sorted(unique_values, key=lambda x: str(x))
    target_mapping = {
        ordered_values[0]: 0,
        ordered_values[1]: 1
    }
    y = y_raw.map(target_mapping).astype(int)

print("Target mapping:")
print(target_mapping)

print("\nEncoded target distribution:")
print(y.value_counts().sort_index())


# %% Cell 13
# ============================================================
# CELL 11 — SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=[TARGET]).copy()

print("Feature matrix shape:", X.shape)
print("Target shape:", y.shape)

print("\nFeatures:")
for col in X.columns:
    print("-", col)


# %% Cell 14
# ============================================================
# CELL 12 — DEFINE EXPECTED FEATURE TYPES
# ============================================================
# Dataset expected from the baldness prediction project:
#
# Numerical:
#   Age
#
# Categorical:
#   Genetics
#   Hormonal Changes
#   Medical Conditions
#   Medications & Treatments
#   Nutritional Deficiencies
#   Stress
#   Poor Hair Care Habits
#   Environmental Factors
#   Smoking
#   Weight Loss
#
# The code also checks the actual dataset columns so that it does
# not silently create missing columns.

EXPECTED_NUMERIC = ["Age"]

EXPECTED_CATEGORICAL = [
    "Genetics",
    "Hormonal Changes",
    "Medical Conditions",
    "Medications & Treatments",
    "Nutritional Deficiencies",
    "Stress",
    "Poor Hair Care Habits",
    "Environmental Factors",
    "Smoking",
    "Weight Loss",
]

numeric_cols = [c for c in EXPECTED_NUMERIC if c in X.columns]
categorical_cols = [c for c in EXPECTED_CATEGORICAL if c in X.columns]

# Add any remaining columns according to their current pandas dtype.
remaining_cols = [
    c for c in X.columns
    if c not in numeric_cols and c not in categorical_cols
]

auto_categorical = X[remaining_cols].select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

auto_numeric = [
    c for c in remaining_cols
    if c not in auto_categorical
]

categorical_cols.extend(auto_categorical)
numeric_cols.extend(auto_numeric)

# Remove duplicates while preserving order.
categorical_cols = list(dict.fromkeys(categorical_cols))
numeric_cols = list(dict.fromkeys(numeric_cols))

print("Numerical columns:")
print(numeric_cols)

print("\nCategorical columns:")
print(categorical_cols)

print("\nTotal features:", len(X.columns))


# %% Cell 15
# ============================================================
# CELL 13 — PREPARE COLUMN TYPES FOR TABPFN
# ============================================================
# Do NOT one-hot encode.
# Do NOT manually standardize/normalize.
#
# TabPFN handles categorical features internally when their
# column indices are supplied.
#
# Missing feature values are retained as missing values.

X = X.copy()

for col in categorical_cols:
    X[col] = X[col].astype("category")

for col in numeric_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")

print("Final dtypes:")
display(X.dtypes)

print("\nMissing values retained for TabPFN:")
display(X.isnull().sum().sort_values(ascending=False))


# %% Cell 16
# ============================================================
# CELL 14 — 70/30 STRATIFIED TRAIN/TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=SEED,
    stratify=y,
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())

print("\nTraining class proportions:")
print(y_train.value_counts(normalize=True).sort_index())

print("\nTesting class proportions:")
print(y_test.value_counts(normalize=True).sort_index())


# %% Cell 17
# ============================================================
# CELL 15 — TABPFN CATEGORICAL FEATURE INDICES
# ============================================================
# IMPORTANT:
# Indices are 0-based and refer to the columns in X_train/X_test.

categorical_indices = [
    X_train.columns.get_loc(col)
    for col in categorical_cols
]

print("Categorical columns:")
for idx, col in zip(categorical_indices, categorical_cols):
    print(f"Index {idx}: {col}")

# ----------------------------------------------------------------------------
# ## TabPFN v2 model
# 
# This is explicitly **TabPFN v2**, not the current default TabPFN model.
# 
# We use:
# 
# `TabPFNClassifier.create_default_for_version(ModelVersion.V2, ...)`
# 
# No hyperparameter tuning is performed.


# %% Cell 19
# ============================================================
# CELL 16 — CREATE TABPFN v2
# ============================================================

tabpfn_v2 = TabPFNClassifier.create_default_for_version(
    ModelVersion.V2,
    device=DEVICE,
    random_state=SEED,
    categorical_features_indices=categorical_indices,
    show_progress_bar=True,
)

print("TabPFN v2 model created successfully.")
print(tabpfn_v2)


# %% Cell 20
# ============================================================
# CELL 17 — TRAIN TABPFN v2
# ============================================================

print("Training TabPFN v2...")
print("Training samples:", X_train.shape[0])
print("Features:", X_train.shape[1])
print("Device:", DEVICE)

start_time = time.time()

tabpfn_v2.fit(X_train, y_train)

training_time = time.time() - start_time

print("\nTraining completed.")
print(f"Training time: {training_time:.2f} seconds")
print(f"Training time: {training_time / 60:.2f} minutes")


# %% Cell 21
# ============================================================
# CELL 18 — PREDICTION
# ============================================================

start_time = time.time()

y_pred = tabpfn_v2.predict(X_test)

predict_time = time.time() - start_time

# TabPFN classifier normally returns probabilities for both classes.
proba = np.asarray(tabpfn_v2.predict_proba(X_test))

print("Prediction shape:", np.asarray(y_pred).shape)
print("Probability shape:", proba.shape)
print(f"Prediction time: {predict_time:.2f} seconds")

# Correct binary class-1 probability.
if proba.ndim == 2 and proba.shape[1] >= 2:
    y_prob = proba[:, 1]
elif proba.ndim == 1:
    y_prob = proba.reshape(-1)
else:
    raise ValueError(
        f"Unexpected predict_proba shape: {proba.shape}"
    )

y_pred = np.asarray(y_pred).reshape(-1)
y_prob = np.asarray(y_prob).reshape(-1)

print("Final y_pred shape:", y_pred.shape)
print("Final y_prob shape:", y_prob.shape)


# %% Cell 22
# ============================================================
# CELL 19 — PREDICTION SANITY CHECK
# ============================================================

print("Number of test labels:", len(y_test))
print("Number of predictions:", len(y_pred))
print("Number of probabilities:", len(y_prob))

assert len(y_test) == len(y_pred) == len(y_prob)

print("\nProbability range:")
print("Minimum:", np.min(y_prob))
print("Maximum:", np.max(y_prob))

print("\nFirst 10 predictions:")
display(pd.DataFrame({
    "Actual": np.asarray(y_test)[:10],
    "Predicted": y_pred[:10],
    "Probability_Class_1": y_prob[:10],
}))


# %% Cell 23
# ============================================================
# CELL 20 — METRICS
# ============================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)

metrics_dict = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "ROC-AUC": roc_auc,
}

print("=" * 55)
print("TABPFN v2 PERFORMANCE")
print("=" * 55)
print(f"Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall   : {recall:.4f} ({recall*100:.2f}%)")
print(f"F1-score : {f1:.4f} ({f1*100:.2f}%)")
print(f"ROC-AUC  : {roc_auc:.4f} ({roc_auc*100:.2f}%)")
print("=" * 55)


# %% Cell 24
# ============================================================
# CELL 21 — CLASSIFICATION REPORT
# ============================================================

print(classification_report(
    y_test,
    y_pred,
    digits=4,
    zero_division=0
))


# %% Cell 25
# ============================================================
# CELL 22 — CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=["Class 0", "Class 1"],
    yticklabels=["Class 0", "Class 1"],
)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("TabPFN v2 Confusion Matrix")
plt.tight_layout()
plt.show()


# %% Cell 26
# ============================================================
# CELL 23 — ROC CURVE
# ============================================================

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, label=f"TabPFN v2 (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("TabPFN v2 ROC Curve")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# %% Cell 27
# ============================================================
# CELL 24 — SAVE PREDICTIONS
# ============================================================

predictions_df = X_test.copy()

predictions_df["Actual"] = np.asarray(y_test)
predictions_df["Predicted"] = y_pred
predictions_df["Probability_Class_1"] = y_prob

PREDICTION_FILE = "TabPFN_v2_Baldness_Predictions.csv"

predictions_df.to_csv(PREDICTION_FILE, index=False)

print("Saved:", PREDICTION_FILE)
print("Rows:", len(predictions_df))
display(predictions_df.head())


# %% Cell 28
# ============================================================
# CELL 25 — SAVE METRICS TO EXCEL
# ============================================================

metrics_output = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "Training Time (seconds)",
        "Prediction Time (seconds)",
        "Training Samples",
        "Testing Samples",
        "Number of Features",
    ],
    "Value": [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc,
        training_time,
        predict_time,
        len(X_train),
        len(X_test),
        X.shape[1],
    ]
})

METRICS_FILE = "TabPFN_v2_Baldness_Metrics.xlsx"

with pd.ExcelWriter(METRICS_FILE, engine="openpyxl") as writer:
    metrics_output.to_excel(
        writer,
        sheet_name="Metrics",
        index=False
    )

    pd.DataFrame(cm).to_excel(
        writer,
        sheet_name="Confusion_Matrix",
        index=False,
        header=False
    )

    pd.DataFrame({
        "False_Positive_Rate": fpr,
        "True_Positive_Rate": tpr,
    }).to_excel(
        writer,
        sheet_name="ROC_Curve_Data",
        index=False
    )

print("Saved:", METRICS_FILE)
display(metrics_output)


# %% Cell 29
# ============================================================
# CELL 26 — FINAL EXPERIMENT SUMMARY
# ============================================================

summary = {
    "Model": "TabPFN v2",
    "Model Version": "ModelVersion.V2",
    "Split": "70/30 stratified",
    "Random Seed": SEED,
    "Training Samples": len(X_train),
    "Testing Samples": len(X_test),
    "Features": X.shape[1],
    "Categorical Features": len(categorical_cols),
    "Numerical Features": len(numeric_cols),
    "Manual Scaling": "No",
    "One-Hot Encoding": "No",
    "SMOTE": "No",
    "Hyperparameter Tuning": "No",
    "Device": DEVICE,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "ROC-AUC": roc_auc,
}

summary_df = pd.DataFrame(
    list(summary.items()),
    columns=["Setting", "Value"]
)

display(summary_df)


# %% Cell 30
# ============================================================
# CELL 27 — DOWNLOAD OUTPUT FILES
# ============================================================

from google.colab import files

print("Downloading prediction CSV...")
files.download(PREDICTION_FILE)

print("Downloading metrics Excel...")
files.download(METRICS_FILE)
