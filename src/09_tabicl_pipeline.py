# Source notebook: TabICLv2_Baldness_Dataset_Full_Pipeline.ipynb
# Project: From Tabular Data to Text: Comparing Machine Learning, BERT, and Lightweight LLMs for Baldness Prediction
# Generated companion script. Run in a compatible notebook/Colab environment.
# Notebook magics/shell commands are retained as comments; see the .ipynb for execution.

# ----------------------------------------------------------------------------
# # TabICLv2 on the Baldness Dataset
# 
# This Colab implements the **official TabICLv2 downstream inference pipeline** from the SODA-INRIA repository and paper.
# 
# **Task:** binary classification (`Baldness` = 0/1)
# 
# **Important:** TabICLv2 is a pretrained tabular foundation model. For the paper-style zero-shot experiment, `fit()` prepares the training context and preprocessing pipeline; the model is **not trained from scratch on this baldness dataset**. Prediction is performed by in-context learning with the pretrained checkpoint.
# 
# Primary sources:
# - Paper: https://arxiv.org/abs/2602.11139
# - Official GitHub: https://github.com/soda-inria/tabicl


# %% Cell 2
# ============================================================
# 1. Install the official TabICLv2 package
# ============================================================
# NOTEBOOK COMMAND: !pip -q install -U tabicl==2.1.1

# If the exact version is unavailable in a future Colab environment,
# replace the line above with:
# !pip -q install -U tabicl


# %% Cell 3
# ============================================================
# 2. Imports and reproducibility
# ============================================================
import os
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

print("Environment ready.")

# ----------------------------------------------------------------------------
# ## 3. Upload the baldness CSV
# 
# The notebook first looks for `/content/baldness_dataset.csv`. If it is not there, it opens the Colab upload widget.
# 
# The dataset supplied for this experiment contains **10,000 rows and 13 columns**. The target is `Baldness`.
# 
# We intentionally remove `Id` because it is an identifier rather than a predictive clinical/lifestyle feature. We do **not** manually one-hot encode, standardize, or impute the remaining features: the official TabICL preprocessing pipeline is designed to receive a pandas DataFrame and perform its own categorical encoding, missing-value handling, outlier processing, normalization, and feature shuffling.


# %% Cell 5
# ============================================================
# 3. Load dataset
# ============================================================
from pathlib import Path

DATA_PATH = Path("/content/baldness_dataset.csv")

if not DATA_PATH.exists():
    from google.colab import files
    uploaded = files.upload()
    csv_candidates = [name for name in uploaded if name.lower().endswith(".csv")]
    if not csv_candidates:
        raise FileNotFoundError("Please upload a CSV file.")
    DATA_PATH = Path("/content") / csv_candidates[0]

df = pd.read_csv(DATA_PATH)

print("Dataset path:", DATA_PATH)
print("Shape:", df.shape)
display(df.head())
print("\nData types:")
display(df.dtypes)


# %% Cell 6
# ============================================================
# 4. Dataset audit
# ============================================================
TARGET = "Baldness"
ID_COLUMN = "Id"

assert TARGET in df.columns, f"Target column '{TARGET}' was not found."

print("Target distribution:")
display(df[TARGET].value_counts().sort_index())
display(df[TARGET].value_counts(normalize=True).sort_index().rename("proportion"))

print("\nMissing values:")
missing = df.isna().sum().sort_values(ascending=False)
display(missing[missing > 0])

print("\nDuplicate rows:", df.duplicated().sum())

print("\nUnique values per column:")
display(df.nunique(dropna=False).sort_values())

# ----------------------------------------------------------------------------
# ## 5. Define features and target
# 
# `Id` is excluded. All other columns remain in their original pandas dtypes so that TabICL can detect categorical/object columns itself.
# 
# For this dataset, the categorical columns include binary Yes/No variables and multicategory variables such as `Medical Conditions`, `Medications & Treatments`, `Nutritional Deficiencies`, and `Stress`. Missing categorical values are handled by TabICL's built-in preprocessing rather than by manually filling them.
# 
# This is important for reproducing the intended TabICL pipeline instead of accidentally creating a different ML pipeline.


# %% Cell 8
# ============================================================
# 5. Feature/target split
# ============================================================
X = df.drop(columns=[TARGET, ID_COLUMN], errors="ignore").copy()
y = df[TARGET].astype(int).copy()

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Features:")
print(list(X.columns))


# %% Cell 9
# ============================================================
# 6. Stratified train/test split
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y,
)

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))
print("\nTraining class distribution:")
display(y_train.value_counts(normalize=True).sort_index())
print("Test class distribution:")
display(y_test.value_counts(normalize=True).sort_index())

# ----------------------------------------------------------------------------
# ## 7. Official TabICLv2 preprocessing/model configuration
# 
# The official implementation exposes the following relevant defaults/configuration:
# 
# - `n_estimators=8`: ensemble members
# - `norm_methods=None`: the implementation uses its default normalization ensemble
# - `feat_shuffle_method="latin"`: feature permutation for ensemble diversity
# - `class_shuffle_method="shift"`: class-label permutation for ensemble diversity
# - `outlier_threshold=4.0`: outlier detection/clipping threshold
# - `average_logits=True`
# - TabICLv2 classifier checkpoint: `tabicl-classifier-v2-20260212.ckpt`
# - automatic device selection; Colab GPU is recommended
# 
# The repository documents that TabICL preprocessing performs categorical detection/ordinal encoding, separate missing categories for categorical variables, mean imputation for numerical missing values, outlier processing, feature scaling/normalization, and feature shuffling.
# 
# We therefore **do not add a separate StandardScaler, OneHotEncoder, SMOTE, or manual imputer** in the main experiment.


# %% Cell 11
# ============================================================
# 7. Create the official TabICLv2 classifier
# ============================================================
import torch
from tabicl import TabICLClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

clf = TabICLClassifier(
    n_estimators=8,
    norm_methods=None,
    feat_shuffle_method="latin",
    class_shuffle_method="shift",
    outlier_threshold=4.0,
    softmax_temperature=0.9,
    average_logits=True,
    support_many_classes=True,
    batch_size=8,
    kv_cache=False,
    model_path=None,                  # use official pretrained v2 checkpoint
    allow_auto_download=True,
    checkpoint_version="tabicl-classifier-v2-20260212.ckpt",
    device=DEVICE,
    use_amp="auto",
    offload_mode="auto",
    random_state=SEED,
    verbose=True,
)

print("Device:", DEVICE)
print("CUDA available:", torch.cuda.is_available())

# ----------------------------------------------------------------------------
# ## 8. Fit the TabICLv2 estimator
# 
# This is the key distinction from conventional models such as Random Forest or XGBoost:
# 
# **`clf.fit(X_train, y_train)` does not perform ordinary gradient-based training of TabICLv2 on this dataset.** It prepares the training examples as the in-context learning context and fits the associated preprocessing/ensemble machinery. The pretrained Transformer checkpoint contains the learned foundation-model parameters.
# 
# The paper's benchmark setting is specifically designed around this pretrained, no-hyperparameter-tuning inference paradigm.


# %% Cell 13
# ============================================================
# 8. Fit / prepare the in-context learning estimator
# ============================================================
import time

t0 = time.time()
clf.fit(X_train, y_train)
fit_seconds = time.time() - t0

print(f"Fit/preparation time: {fit_seconds:.2f} seconds")


# %% Cell 14
# ============================================================
# 9. Test-set prediction
# ============================================================
t0 = time.time()

y_test_proba = clf.predict_proba(X_test)
y_test_pred = clf.predict(X_test)

predict_seconds = time.time() - t0

# Binary class-1 probability
if y_test_proba.shape[1] != 2:
    raise ValueError(f"Expected binary classification, got shape {y_test_proba.shape}")

p1_test = y_test_proba[:, 1]

print(f"Prediction time: {predict_seconds:.2f} seconds")
print("Probability shape:", y_test_proba.shape)
print("First 10 predictions:", y_test_pred[:10])
print("First 10 class-1 probabilities:", np.round(p1_test[:10], 4))

# ----------------------------------------------------------------------------
# ## 10. Final test metrics
# 
# These are the main requested metrics on the **held-out 20% test set**:
# 
# - Accuracy
# - Precision
# - Recall
# - F1-score
# - ROC-AUC
# 
# The first four use the default classification decision (`argmax`/class prediction). ROC-AUC uses the predicted probability for class 1.


# %% Cell 16
# ============================================================
# 10. Test metrics
# ============================================================
test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred, zero_division=0)
test_recall = recall_score(y_test, y_test_pred, zero_division=0)
test_f1 = f1_score(y_test, y_test_pred, zero_division=0)
test_auc = roc_auc_score(y_test, p1_test)

results = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
    "Test Score": [
        test_accuracy,
        test_precision,
        test_recall,
        test_f1,
        test_auc,
    ],
})

display(results.style.format({"Test Score": "{:.4f}"}))

print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_test_pred,
        target_names=["No Baldness (0)", "Baldness (1)"],
        digits=4,
        zero_division=0,
    )
)


# %% Cell 17
# ============================================================
# 11. Confusion matrix
# ============================================================
cm = confusion_matrix(y_test, y_test_pred)

fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Baldness", "Baldness"],
)
disp.plot(ax=ax, values_format="d", cmap="Blues")
ax.set_title("TabICLv2 — Test Confusion Matrix")
plt.tight_layout()
plt.show()


# %% Cell 18
# ============================================================
# 12. ROC curve
# ============================================================
fpr, tpr, thresholds = roc_curve(y_test, p1_test)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"TabICLv2 (AUC = {test_auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("TabICLv2 — Test ROC Curve")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.show()

# ----------------------------------------------------------------------------
# ## 13. Optional: in-sample training-set diagnostics
# 
# Because TabICL is an in-context learner rather than a conventional epoch-trained classifier, **test metrics are the primary result**.
# 
# The following cell calculates in-sample predictions on `X_train` only as a diagnostic. Do not present this as "training accuracy" equivalent to a conventional neural-network training curve.


# %% Cell 20
# ============================================================
# 13. Optional in-sample diagnostics
# ============================================================
y_train_pred = clf.predict(X_train)
y_train_proba = clf.predict_proba(X_train)[:, 1]

train_results = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
    "In-sample Train Score": [
        accuracy_score(y_train, y_train_pred),
        precision_score(y_train, y_train_pred, zero_division=0),
        recall_score(y_train, y_train_pred, zero_division=0),
        f1_score(y_train, y_train_pred, zero_division=0),
        roc_auc_score(y_train, y_train_proba),
    ],
})

display(train_results.style.format({"In-sample Train Score": "{:.4f}"}))


# %% Cell 21
# ============================================================
# 14. Save final test metrics and predictions
# ============================================================
output_dir = Path("/content/tabicl_baldness_outputs")
output_dir.mkdir(exist_ok=True)

results.to_csv(output_dir / "tabiclv2_baldness_test_metrics.csv", index=False)

predictions = X_test.copy()
predictions["Actual_Baldness"] = y_test.to_numpy()
predictions["Predicted_Baldness"] = y_test_pred
predictions["Predicted_Probability_Baldness_1"] = p1_test
predictions.to_csv(output_dir / "tabiclv2_baldness_test_predictions.csv", index=False)

print("Saved:")
for p in sorted(output_dir.iterdir()):
    print(" -", p.name)

# ----------------------------------------------------------------------------
# ## 15. Exact pipeline used
# 
# ```text
# Baldness CSV
#     ↓
# Load as pandas DataFrame
#     ↓
# Remove target (Baldness) from X
#     ↓
# Remove identifier (Id)
#     ↓
# Stratified 80/20 train-test split
#     ↓
# X_train + y_train
#     ↓
# Official TabICLv2 preprocessing
#     ├── categorical detection
#     ├── ordinal encoding of categorical features
#     ├── separate missing category for categorical variables
#     ├── mean imputation for numerical missing values
#     ├── outlier detection/removal/clipping
#     ├── normalization/scaling ensemble
#     └── feature shuffling for ensemble diversity
#     ↓
# 8-member TabICLv2 ensemble
#     ↓
# Pretrained Transformer / in-context learning
#     ↓
# X_test
#     ↓
# predict_proba + predict
#     ↓
# Accuracy / Precision / Recall / F1 / ROC-AUC
#     ↓
# Confusion Matrix + ROC Curve + CSV results
# ```
# 
# ### What is *not* reproduced locally
# 
# The enormous TabICLv2 pretraining process is **not** performed on this 10,000-row baldness dataset. The released v2 checkpoint was already pretrained by the authors on millions of synthetic tabular datasets. Reproducing that pretraining would require substantial GPU compute and is not the intended downstream usage.
# 
# The paper describes the three-stage pretraining curriculum, synthetic causal prior, repeated feature grouping, target-aware embedding, QASSMax, and Muon optimizer. Those components are already encoded in the released pretrained checkpoint used here.

# ----------------------------------------------------------------------------
# ## 16. Interpretation for the baldness study
# 
# This is a **binary classification** experiment:
# 
# - `0` → No Baldness
# - `1` → Baldness
# 
# The dataset has 10,000 samples and 12 usable predictor columns after removing `Id`. Its missing categorical values are intentionally left for TabICL's own preprocessing.
# 
# For a research report, the **held-out test metrics** from Section 10 should be the headline result. The in-sample metrics in Section 13 are diagnostic only.
# 
# If you later want a second experiment, a useful comparison is:
# 1. TabICLv2 zero-shot (this notebook)
# 2. TabICLv2 fine-tuned on the baldness training set
# 3. Conventional baselines such as Logistic Regression, Random Forest, XGBoost/CatBoost
# 
# That comparison would distinguish the benefit of the pretrained foundation model from ordinary supervised tabular learning.
