# Source notebook: iLTM_Baldness_FINAL_Paper_GitHub_Aligned.ipynb
# Project: From Tabular Data to Text: Comparing Machine Learning, BERT, and Lightweight LLMs for Baldness Prediction
# Generated companion script. Run in a compatible notebook/Colab environment.
# Notebook magics/shell commands are retained as comments; see the .ipynb for execution.

# ----------------------------------------------------------------------------
# # iLTM Baldness Classification — Final Paper/GitHub-Aligned Notebook
# 
# This notebook applies the **official pretrained iLTM model** to the Baldness Risk Factor dataset.
# 
# ### Configuration used
# - Checkpoint: **`xgbrconcat`**
# - This checkpoint is the official **Robust preprocessing + XGBoost embeddings + concatenation** configuration.
# - 70/30 stratified train/test split
# - No external `SimpleImputer`, `OneHotEncoder`, or `StandardScaler`
# - iLTM handles categorical features and missing values
# - 4-predictor ensemble
# - End-to-end fine-tuning
# - Retrieval **OFF** for the main experiment
# - Accuracy, Precision, Recall, F1, ROC-AUC
# - Confusion matrix, ROC curve, classification report
# - Excel export
# 
# **Important scientific distinction:** this is an application of the authors' released pretrained checkpoint. It does not reproduce the original iLTM meta-training on 1,806 datasets.

# ----------------------------------------------------------------------------
# ## Why retrieval is OFF
# 
# The paper treats retrieval as optional and reports that retrieval is not uniformly beneficial for classification. The main experiment therefore uses the paper's `xgbrconcat` configuration with ensembling and fine-tuning, without claiming retrieval is beneficial for this dataset.
# 
# The paper's inference procedure is: fit the selected embedding/preprocessing on training data, choose a generation subset from training data, generate task-specific weights with the fixed pretrained hypernetwork, predict test data, and optionally fine-tune and/or ensemble.


# %% Cell 3
# ============================================================
# CELL 1 — INSTALL THE OFFICIAL PACKAGE
# ============================================================

# NOTEBOOK COMMAND: !pip -q install -U iltm openpyxl xlsxwriter scikit-learn pandas numpy matplotlib seaborn

print("Official iLTM package installed/updated.")


# %% Cell 4
# ============================================================
# CELL 2 — IMPORTS AND REPRODUCIBILITY
# ============================================================

import os
import random
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

from iltm import iLTMClassifier

warnings.filterwarnings("ignore")

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

print("PyTorch :", torch.__version__)
print("Device  :", DEVICE)

if torch.cuda.is_available():
    print("GPU     :", torch.cuda.get_device_name(0))

# ----------------------------------------------------------------------------
# ## Dataset path
# 
# Change `DATA_PATH` only if your CSV is stored somewhere else.
# 
# The code tries common Kaggle and Colab locations automatically.


# %% Cell 6
# ============================================================
# CELL 3 — LOAD BALDNESS DATASET
# ============================================================

DATA_PATH = "/kaggle/input/baldness-risk-factor-dataset/baldness_dataset.csv"

candidate_paths = [
    DATA_PATH,
    "/content/baldness_dataset.csv",
    "/kaggle/working/baldness_dataset.csv",
    "baldness_dataset.csv"
]

DATA_PATH = next((p for p in candidate_paths if os.path.exists(p)), None)

if DATA_PATH is None:
    raise FileNotFoundError(
        "baldness_dataset.csv was not found. "
        "Upload the CSV and set DATA_PATH to its exact location."
    )

df = pd.read_csv(DATA_PATH)

print("Dataset:", DATA_PATH)
print("Shape:", df.shape)
display(df.head())


# %% Cell 7
# ============================================================
# CELL 4 — DATA AUDIT
# ============================================================

print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
display(df.dtypes.to_frame("dtype"))

print("\nMissing values:")
missing = df.isna().sum().sort_values(ascending=False)
display(missing[missing > 0].to_frame("missing_count"))

print("\nDuplicate rows:", int(df.duplicated().sum()))

if "Baldness" not in df.columns:
    raise ValueError("Target column 'Baldness' was not found.")

print("\nTarget distribution:")
display(df["Baldness"].value_counts(dropna=False).sort_index().to_frame("count"))


# %% Cell 8
# ============================================================
# CELL 5 — BASIC DATA CLEANING
# ============================================================

TARGET = "Baldness"

# Remove identifier columns only.
ID_COLUMNS = [c for c in ["Id", "ID", "id"] if c in df.columns]

if ID_COLUMNS:
    df = df.drop(columns=ID_COLUMNS)
    print("Removed ID columns:", ID_COLUMNS)
else:
    print("No ID column found.")

# Target must be present.
before = len(df)
df = df.dropna(subset=[TARGET]).reset_index(drop=True)
print("Rows removed because target was missing:", before - len(df))

# Convert common binary target representations to 0/1.
unique_target = pd.Series(df[TARGET]).dropna().unique().tolist()

if set(unique_target).issubset({0, 1}):
    df[TARGET] = df[TARGET].astype(int)
else:
    mapping = {
        "0": 0, "1": 1,
        "No": 0, "Yes": 1,
        "no": 0, "yes": 1,
        "False": 0, "True": 1,
        "false": 0, "true": 1
    }

    converted = df[TARGET].map(lambda x: mapping.get(str(x).strip(), np.nan))

    if converted.isna().any():
        raise ValueError(
            "Baldness must be binary. Found unsupported values: "
            + str(unique_target)
        )

    df[TARGET] = converted.astype(int)

print("\nFinal shape:", df.shape)
print("\nFinal target distribution:")
display(df[TARGET].value_counts().sort_index().to_frame("count"))


# %% Cell 9
# ============================================================
# CELL 6 — FEATURES AND TARGET
# ============================================================

X = df.drop(columns=[TARGET]).copy()
y = df[TARGET].copy()

print("X:", X.shape)
print("y:", y.shape)

categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=[np.number]
).columns.tolist()

print("\nCategorical columns:")
print(categorical_columns)

print("\nNumerical columns:")
print(numerical_columns)

# ----------------------------------------------------------------------------
# ## Important preprocessing decision
# 
# Do **not** manually apply median/mode imputation, one-hot encoding, or StandardScaler before iLTM.
# 
# The official iLTM implementation states that it automatically handles:
# - feature scaling
# - categorical features
# - missing values
# 
# For `xgbrconcat`, the checkpoint selects the robust-preprocessing + XGBoost-embedding + concatenation configuration.
# 
# Therefore the raw feature DataFrame is passed to iLTM after only removing the identifier and separating the target.


# %% Cell 11
# ============================================================
# CELL 7 — STRATIFIED 70/30 SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=SEED,
    stratify=y
)

X_train = X_train.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

print("Training:", X_train.shape, y_train.shape)
print("Testing :", X_test.shape, y_test.shape)

print("\nTrain class distribution:")
display(y_train.value_counts().sort_index().to_frame("count"))

print("\nTest class distribution:")
display(y_test.value_counts().sort_index().to_frame("count"))


# %% Cell 12
# ============================================================
# CELL 8 — CATEGORICAL FEATURE INDICES FOR iLTM
# ============================================================

cat_features = [
    X_train.columns.get_loc(col)
    for col in categorical_columns
    if col in X_train.columns
]

print("Categorical feature names:", categorical_columns)
print("Categorical feature indices:", cat_features)

# ----------------------------------------------------------------------------
# ## Official iLTM configuration
# 
# The paper describes `xgbrconcat`/RX as the combination of:
# - robust preprocessing
# - XGBoost tree embeddings
# - concatenation
# 
# The paper's released model then uses the fixed-size embedding and pretrained hypernetwork to generate the task-specific main network.
# 
# The official package exposes:
# - `checkpoint`
# - `n_ensemble`
# - `batch_size`
# - `cat_features`
# - `finetuning`
# - `do_retrieval`
# - `voting`
# 
# The experiment below uses the published architecture through the official pretrained checkpoint rather than manually reimplementing internal layers.


# %% Cell 14
# ============================================================
# CELL 9 — CREATE OFFICIAL PRETRAINED iLTM
# ============================================================

iltm_model = iLTMClassifier(
    checkpoint="xgbrconcat",
    device=DEVICE,
    n_ensemble=4,
    batch_size=2048,
    cat_features=cat_features,
    finetuning=True,
    do_retrieval=False,
    voting="soft"
)

print("iLTM configuration")
print("-------------------")
print("checkpoint    : xgbrconcat")
print("device        :", DEVICE)
print("n_ensemble   : 4")
print("batch_size   : 2048")
print("finetuning   : True")
print("retrieval    : False")
print("voting       : soft")

# ----------------------------------------------------------------------------
# ## Fit iLTM
# 
# The fit call lets the official implementation perform the dataset-specific embedding/preprocessing, generation of task-specific weights, ensemble generation, and requested fine-tuning.
# 
# No separate sklearn preprocessing pipeline is fitted here.


# %% Cell 16
# ============================================================
# CELL 10 — TRAIN / ADAPT iLTM
# ============================================================

FIT_MAX_TIME = 1800  # 30 minutes; increase if your runtime permits

print("=" * 80)
print("FITTING iLTM")
print("=" * 80)

start_fit = time.time()

iltm_model.fit(
    X_train,
    y_train,
    fit_max_time=FIT_MAX_TIME
)

fit_time = time.time() - start_fit

print("\nCompleted.")
print(f"Fit time: {fit_time:.2f} sec ({fit_time/60:.2f} min)")


# %% Cell 17
# ============================================================
# CELL 11 — PREDICTIONS
# ============================================================

start_pred = time.time()

y_pred = np.asarray(
    iltm_model.predict(X_test)
).astype(int)

prediction_time = time.time() - start_pred

try:
    y_proba = np.asarray(
        iltm_model.predict_proba(X_test)
    )[:, 1]
except Exception as e:
    print("predict_proba unavailable:", repr(e))
    y_proba = None

print("Predictions:", len(y_pred))
print(f"Prediction time: {prediction_time:.4f} sec")


# %% Cell 18
# ============================================================
# CELL 12 — FINAL METRICS
# ============================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

if y_proba is not None:
    roc_auc = roc_auc_score(y_test, y_proba)
else:
    roc_auc = np.nan

results = pd.DataFrame([{
    "Model": "iLTM (xgbrconcat)",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "ROC-AUC": roc_auc,
    "Fit Time (sec)": fit_time,
    "Prediction Time (sec)": prediction_time
}])

print("=" * 80)
print("FINAL RESULT")
print("=" * 80)

display(results.style.format({
    "Accuracy": "{:.4f}",
    "Precision": "{:.4f}",
    "Recall": "{:.4f}",
    "F1-score": "{:.4f}",
    "ROC-AUC": "{:.4f}",
    "Fit Time (sec)": "{:.2f}",
    "Prediction Time (sec)": "{:.4f}"
}))

print("\nPercentage form")
print(f"Accuracy : {accuracy*100:.2f}%")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall   : {recall*100:.2f}%")
print(f"F1-score : {f1*100:.2f}%")
if not np.isnan(roc_auc):
    print(f"ROC-AUC  : {roc_auc*100:.2f}%")


# %% Cell 19
# ============================================================
# CELL 13 — CLASSIFICATION REPORT
# ============================================================

print(classification_report(
    y_test,
    y_pred,
    target_names=["No Baldness (0)", "Baldness (1)"],
    digits=4,
    zero_division=0
))


# %% Cell 20
# ============================================================
# CELL 14 — CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Baldness", "Baldness"],
    yticklabels=["No Baldness", "Baldness"]
)

plt.title("iLTM — Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()


# %% Cell 21
# ============================================================
# CELL 15 — ROC CURVE
# ============================================================

if y_proba is not None:

    fpr, tpr, _ = roc_curve(y_test, y_proba)

    plt.figure(figsize=(7, 5))
    plt.plot(
        fpr,
        tpr,
        label=f"iLTM (AUC = {roc_auc:.4f})"
    )
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("iLTM — ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

else:
    print("ROC curve skipped because probability predictions were unavailable.")


# %% Cell 22
# ============================================================
# CELL 16 — SAVE INDIVIDUAL PREDICTIONS
# ============================================================

prediction_table = X_test.copy()
prediction_table["Actual_Baldness"] = y_test.values
prediction_table["Predicted_Baldness"] = y_pred

if y_proba is not None:
    prediction_table["Baldness_Probability"] = y_proba

display(prediction_table.head(20))


# %% Cell 23
# ============================================================
# CELL 17 — EXPORT EVERYTHING TO EXCEL
# ============================================================

RESULT_FILE = "iLTM_Baldness_Final_Result.xlsx"

report_dict = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

classification_df = pd.DataFrame(report_dict).transpose()

cm_df = pd.DataFrame(
    cm,
    index=["Actual 0", "Actual 1"],
    columns=["Predicted 0", "Predicted 1"]
)

with pd.ExcelWriter(RESULT_FILE, engine="xlsxwriter") as writer:

    results.to_excel(
        writer,
        sheet_name="iLTM Result",
        index=False
    )

    classification_df.to_excel(
        writer,
        sheet_name="Classification Report"
    )

    cm_df.to_excel(
        writer,
        sheet_name="Confusion Matrix"
    )

    prediction_table.to_excel(
        writer,
        sheet_name="Predictions",
        index=False
    )

print("Created:", RESULT_FILE)


# %% Cell 24
# ============================================================
# CELL 18 — FINAL REPORT-READY TABLE
# ============================================================

final_table = results.copy()

for col in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
    final_table[col] = (final_table[col] * 100).round(2)

display(final_table)

# ----------------------------------------------------------------------------
# # Methodology text for the report
# 
# ### iLTM-based Classification
# 
# The Baldness Risk Factor dataset was evaluated using the publicly released pretrained iLTM model. The `xgbrconcat` checkpoint was selected, corresponding to the combination of robust tabular preprocessing and XGBoost-based tree embeddings followed by concatenation. The dataset was divided into training and testing subsets using a stratified 70:30 split. Identifier columns were removed, while categorical feature indices were supplied directly to iLTM. No external imputation, one-hot encoding, or standard scaling was applied because the official iLTM implementation handles categorical variables, missing values, and feature scaling internally.
# 
# Following the iLTM inference procedure, the selected embedding/preprocessing transformation is fitted using the training data. A generation subset from the training data is transformed and provided to the pretrained hypernetwork, which generates task-specific weights for the main MLP. The resulting model is applied to the held-out test set. Four generated predictors are used for ensembling, and end-to-end fine-tuning is enabled. Retrieval augmentation is not used in the main experiment because it is an optional component and its benefit is dataset-dependent for classification.
# 
# Performance is reported using accuracy, precision, recall, F1-score, and ROC-AUC, together with a confusion matrix and ROC curve.
# 
# **Reproducibility note:** The experiment applies the released pretrained iLTM checkpoint; it does not reproduce the original meta-training stage over the authors' 1,806-dataset meta-training collection.
