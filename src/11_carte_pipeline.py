# Source notebook: CARTE_Baldness_Correct_Paper_GitHub_Colab.ipynb
# Project: From Tabular Data to Text: Comparing Machine Learning, BERT, and Lightweight LLMs for Baldness Prediction
# Generated companion script. Run in a compatible notebook/Colab environment.
# Notebook magics/shell commands are retained as comments; see the .ipynb for execution.

# ----------------------------------------------------------------------------
# # CARTE Baldness Prediction — Paper/GitHub-Aligned Colab
# 
# This notebook implements the **CARTE (Context-Aware Representation of Table Entries)** single-table classification pipeline using the official `soda-inria/carte` implementation.
# 
# ### What is corrected compared with the previous notebook
# 
# - Uses the official `Table2GraphTransformer` → `CARTEClassifier` pipeline.
# - Uses the official FastText `cc.en.300.bin` embedding.
# - Lets CARTE perform its own numerical `PowerTransformer`/Yeo–Johnson preprocessing.
# - Does **not** median/mode-impute missing feature values; CARTE omits missing cells from the row graph.
# - Does **not** one-hot encode or label-encode predictor columns.
# - Does not automatically deduplicate rows, because the CARTE paper explicitly says its graph transformation does not require deduplication.
# - Removes only constant columns and columns with >50% missing values, following the paper's minimal preprocessing rule.
# - Uses a stratified 70/30 external test split for your baldness experiment.
# - Uses `num_model=10` bagging with internal validation/early stopping.
# - Uses the pretrained CARTE checkpoint.
# - Correctly handles the current CARTE binary `predict_proba()` API: it returns a **1-D class-1 probability array**, so `[:, 1]` must NOT be used.
# - Exports Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, predictions, and configuration.
# 
# > This is an application of CARTE to your baldness dataset. It is not a claim that the baldness dataset itself is one of the CARTE paper's benchmark datasets.

# ----------------------------------------------------------------------------
# ## 1. Install CARTE and dependencies


# %% Cell 3
# NOTEBOOK COMMAND: !pip -q install -U carte-ai huggingface_hub fasttext-wheel
# NOTEBOOK COMMAND: !pip -q install -U pandas numpy scipy scikit-learn matplotlib seaborn openpyxl


# %% Cell 4
import os
import time
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from google.colab import files
from huggingface_hub import hf_hub_download

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix, roc_curve
)

import carte_ai
from carte_ai import Table2GraphTransformer, CARTEClassifier
from carte_ai.configs.directory import config_directory

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TARGET = "Baldness"
TEST_SIZE = 0.30

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

print("=" * 80)
print("CARTE ENVIRONMENT")
print("=" * 80)
print("CARTE version:", getattr(carte_ai, "__version__", "unknown"))
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("Pretrained checkpoint:", config_directory["pretrained_model"])

# ----------------------------------------------------------------------------
# ## 2. Upload the baldness CSV
# 
# Expected target column: `Baldness`.
# 
# If an `Id` column exists, it is removed because it is an identifier rather than a predictive feature.


# %% Cell 6
print("Upload your baldness CSV file:")
uploaded = files.upload()

csv_files = [name for name in uploaded.keys() if name.lower().endswith(".csv")]
if not csv_files:
    raise FileNotFoundError("No CSV file was uploaded.")

DATA_PATH = csv_files[0]
df = pd.read_csv(DATA_PATH)

print(f"Loaded: {DATA_PATH}")
print("Original shape:", df.shape)
display(df.head())


# %% Cell 7
df_model = df.copy()

if "Id" in df_model.columns:
    df_model = df_model.drop(columns=["Id"])
    print("Removed identifier column: Id")

if TARGET not in df_model.columns:
    raise ValueError(
        f"Target '{TARGET}' not found. Available columns: {list(df_model.columns)}"
    )

print("\nColumns:")
for i, col in enumerate(df_model.columns, 1):
    print(f"{i:2d}. {col}")

print("\nData types:")
display(df_model.dtypes.to_frame("dtype"))

print("\nMissing values:")
display(df_model.isna().sum().to_frame("missing_count"))

print("\nDuplicate rows present:", int(df_model.duplicated().sum()))

# ----------------------------------------------------------------------------
# ## 3. Target preparation
# 
# Rows with a missing target cannot be used for supervised training, so they are removed.
# 
# Only the target is encoded. Feature columns remain in their original semantic form for CARTE.


# %% Cell 9
y_raw = df_model[TARGET].copy()
X_full = df_model.drop(columns=[TARGET]).copy()

valid_target = ~y_raw.isna()
if not valid_target.all():
    removed = int((~valid_target).sum())
    print(f"Removing {removed} rows with missing target.")
    X_full = X_full.loc[valid_target].reset_index(drop=True)
    y_raw = y_raw.loc[valid_target].reset_index(drop=True)

target_encoder = LabelEncoder()
y = target_encoder.fit_transform(y_raw.astype(str))

if len(target_encoder.classes_) != 2:
    raise ValueError(
        f"CARTE binary classifier expected 2 classes, found "
        f"{len(target_encoder.classes_)}: {list(target_encoder.classes_)}"
    )

print("Target classes:", list(target_encoder.classes_))
print("Encoded mapping:")
for i, cls in enumerate(target_encoder.classes_):
    print(f"  {i} -> {cls}")

display(pd.Series(y).value_counts().sort_index().rename("count").to_frame())

# ----------------------------------------------------------------------------
# ## 4. External 70/30 stratified train/test split
# 
# The CARTE estimator will create its own internal validation splits for early stopping and bagging. The 30% test set below is kept untouched for final evaluation.


# %% Cell 11
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_full,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Train shape:", X_train_raw.shape)
print("Test shape :", X_test_raw.shape)

print("\nTrain class distribution:")
display(pd.Series(y_train).value_counts().sort_index().rename("count").to_frame())

print("\nTest class distribution:")
display(pd.Series(y_test).value_counts().sort_index().rename("count").to_frame())

# ----------------------------------------------------------------------------
# ## 5. CARTE paper-style minimal feature preprocessing
# 
# The paper describes minimal preprocessing: remove columns that have only one unique value or missing values in more than half of the dataset.
# 
# This decision is made from the **training set only** to avoid test-set information leakage.
# 
# ### Missing values
# Do not median/mode impute them. CARTE's graph construction omits the missing cell from that row's graph.
# 
# ### Duplicate rows
# The default is to keep them, because the CARTE paper states that its graph transformation does not require deduplication. If your research protocol requires deduplication, change `REMOVE_DUPLICATES` explicitly and report it.


# %% Cell 13
REMOVE_DUPLICATES = False

X_train = X_train_raw.copy()
X_test = X_test_raw.copy()

if REMOVE_DUPLICATES:
    train_keep = ~X_train.duplicated(keep="first")
    X_train = X_train.loc[train_keep].reset_index(drop=True)
    y_train = np.asarray(y_train)[train_keep.to_numpy()]
    print("Duplicate rows removed from TRAIN only.")
else:
    print("Duplicate removal disabled (CARTE-aligned default).")

keep_columns = []
dropped_constant = []
dropped_too_missing = []

for col in X_train.columns:
    n_unique = X_train[col].nunique(dropna=True)
    missing_fraction = X_train[col].isna().mean()

    if n_unique <= 1:
        dropped_constant.append(col)
    elif missing_fraction > 0.50:
        dropped_too_missing.append(col)
    else:
        keep_columns.append(col)

X_train = X_train[keep_columns].copy()
X_test = X_test[keep_columns].copy()

print("Kept features:", len(keep_columns))
print(keep_columns)
print("\nDropped constant:", dropped_constant)
print("Dropped >50% missing:", dropped_too_missing)

display(X_train.isna().sum().rename("missing_count").to_frame())

# ----------------------------------------------------------------------------
# ## 6. Make categorical columns explicit
# 
# CARTE detects categorical features from pandas `object` dtype.
# 
# For your baldness dataset, `Age` is numerical and the other known predictors are categorical. The list below is only applied when those columns exist. This avoids accidentally treating binary categorical columns stored as `0/1` numbers as continuous variables.


# %% Cell 15
FORCE_CATEGORICAL_COLUMNS = [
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

for col in FORCE_CATEGORICAL_COLUMNS:
    if col in X_train.columns:
        # object dtype is required by the current CARTE transformer for categorical detection.
        X_train[col] = X_train[col].astype(object)
        X_test[col] = X_test[col].astype(object)

print("Final feature dtypes:")
display(X_train.dtypes.to_frame("dtype"))

# ----------------------------------------------------------------------------
# ## 7. Download FastText and create Table2GraphTransformer
# 
# The official CARTE README uses `hi-paris/fastText` and `cc.en.300.bin`.
# 
# The current official transformer internally uses scikit-learn's `PowerTransformer` for numerical variables. Therefore, there is no separate manual Yeo–Johnson preprocessing block here.


# %% Cell 17
print("Downloading FastText cc.en.300.bin ...")

fasttext_path = hf_hub_download(
    repo_id="hi-paris/fastText",
    filename="cc.en.300.bin"
)

print("FastText path:", fasttext_path)

preprocessor = Table2GraphTransformer(
    fasttext_model_path=fasttext_path,
    n_components=300,
    n_jobs=1
)

print("Table2GraphTransformer initialized.")


# %% Cell 18
# IMPORTANT:
# fit_transform() receives y_train so training graph objects contain targets.
# transform(X_test) is then called without y, so test graph objects do not
# accidentally receive training labels.

t0 = time.time()

X_train_graph = preprocessor.fit_transform(
    X_train,
    y=np.asarray(y_train)
)

graph_train_time = time.time() - t0

t0 = time.time()

X_test_graph = preprocessor.transform(
    X_test
)

graph_test_time = time.time() - t0

print(f"Training graph conversion: {graph_train_time:.2f} s")
print(f"Test graph conversion    : {graph_test_time:.2f} s")
print("Training graphs:", len(X_train_graph))
print("Test graphs    :", len(X_test_graph))

g = X_train_graph[0]
print("\nExample graph:")
print(g)
print("x shape         :", tuple(g.x.shape))
print("edge_index shape:", tuple(g.edge_index.shape))
print("edge_attr shape :", tuple(g.edge_attr.shape))

# ----------------------------------------------------------------------------
# ## 8. Configure the official CARTEClassifier
# 
# The official GitHub example uses `num_model=10` for CARTE's bagging strategy and the pretrained checkpoint.
# 
# The paper describes single-table CARTE as:
# - preprocessing numerical variables with a power transform,
# - fine-tuning the pretrained architecture,
# - using one attention layer for downstream star graphs,
# - using multiple train/validation splits for early stopping,
# - averaging predictions from the resulting models.


# %% Cell 20
NUM_MODELS = 10
LEARNING_RATE = 1e-3

fixed_params = {
    "num_model": NUM_MODELS,
    "random_state": RANDOM_STATE,
    "device": DEVICE,
    "n_jobs": 1,
    "disable_pbar": False,

    # Pretrained CARTE model
    "pretrained_model_path": config_directory["pretrained_model"],

    # Downstream CARTE settings
    "num_layers": 1,
    "load_pretrain": True,
    "freeze_pretrain": True,
    "learning_rate": LEARNING_RATE,
    "batch_size": 16,
    "max_epoch": 500,
    "dropout": 0,
    "val_size": 0.20,
    "cross_validate": False,
    "early_stopping_patience": 40,
}

for k, v in fixed_params.items():
    print(f"{k:30s}: {v}")

carte_model = CARTEClassifier(**fixed_params)

# ----------------------------------------------------------------------------
# ## 9. Train CARTE
# 
# This is the longest-running step. With `NUM_MODELS=10`, CARTE trains a bagged ensemble with internal validation/early stopping.


# %% Cell 22
print("=" * 80)
print("TRAINING CARTE")
print("=" * 80)

train_start = time.time()

carte_model.fit(
    X=X_train_graph,
    y=np.asarray(y_train)
)

training_time = time.time() - train_start

print(f"\nTraining completed in {training_time / 60:.2f} minutes.")
print("Fitted models:", len(carte_model.model_list_))

# ----------------------------------------------------------------------------
# ## 10. Correct binary probability handling
# 
# In the current official CARTE classifier implementation, binary `predict_proba()` returns a **1-D array** of class-1 probabilities.
# 
# Therefore this is correct:
# 
# ```python
# y_prob = carte_model.predict_proba(X_test_graph)
# ```
# 
# and this is **incorrect**:
# 
# ```python
# y_prob[:, 1]
# ```


# %% Cell 24
predict_start = time.time()

y_prob = np.asarray(
    carte_model.predict_proba(X_test_graph)
).reshape(-1)

y_pred = (y_prob >= 0.5).astype(int)

prediction_time = time.time() - predict_start

print("Probability shape:", y_prob.shape)
print("Prediction shape :", y_pred.shape)
print(f"Prediction time  : {prediction_time:.2f} s")

assert len(y_prob) == len(y_test)
assert len(y_pred) == len(y_test)

# ----------------------------------------------------------------------------
# ## 11. Final metrics


# %% Cell 26
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)

metrics_df = pd.DataFrame({
    "Model": ["CARTE"],
    "Accuracy (%)": [accuracy * 100],
    "Precision (%)": [precision * 100],
    "Recall (%)": [recall * 100],
    "F1 Score (%)": [f1 * 100],
    "ROC-AUC (%)": [roc_auc * 100],
    "Graph Train Time (s)": [graph_train_time],
    "Graph Test Time (s)": [graph_test_time],
    "Training Time (s)": [training_time],
    "Prediction Time (s)": [prediction_time]
})

print("=" * 60)
print("CARTE FINAL RESULTS")
print("=" * 60)

for metric in [
    "Accuracy (%)", "Precision (%)", "Recall (%)",
    "F1 Score (%)", "ROC-AUC (%)"
]:
    print(f"{metric:<20}: {metrics_df.loc[0, metric]:.4f}%")

display(metrics_df.round(4))


# %% Cell 27
classification_df = pd.DataFrame(
    classification_report(
        y_test,
        y_pred,
        target_names=[str(x) for x in target_encoder.classes_],
        output_dict=True,
        zero_division=0
    )
).transpose()

display(classification_df.round(4))

# ----------------------------------------------------------------------------
# ## 12. Confusion matrix


# %% Cell 29
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=target_encoder.classes_,
    yticklabels=target_encoder.classes_
)
plt.title("CARTE Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("CARTE_Baldness_Confusion_Matrix.png", dpi=300, bbox_inches="tight")
plt.show()

# ----------------------------------------------------------------------------
# ## 13. ROC curve


# %% Cell 31
fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, label=f"CARTE (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("CARTE ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("CARTE_Baldness_ROC.png", dpi=300, bbox_inches="tight")
plt.show()

# ----------------------------------------------------------------------------
# ## 14. Export results to Excel


# %% Cell 33
prediction_results = X_test_raw.reset_index(drop=True).copy()

prediction_results["Actual_Encoded"] = y_test
prediction_results["Predicted_Encoded"] = y_pred
prediction_results["Actual_Label"] = target_encoder.inverse_transform(y_test)
prediction_results["Predicted_Label"] = target_encoder.inverse_transform(y_pred)
prediction_results["Probability_Class_1"] = y_prob
prediction_results["Correct"] = (y_test == y_pred)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual_{x}" for x in target_encoder.classes_],
    columns=[f"Predicted_{x}" for x in target_encoder.classes_]
)

config_df = pd.DataFrame({
    "Parameter": list(fixed_params.keys()),
    "Value": [str(v) for v in fixed_params.values()]
})

run_info_df = pd.DataFrame({
    "Item": [
        "Dataset",
        "Original rows",
        "Rows after target filtering",
        "Train rows",
        "Test rows",
        "Features used",
        "Constant columns removed",
        ">50% missing columns removed",
        "Duplicate removal enabled",
        "Duplicate rows in original cleaned table",
        "Target classes"
    ],
    "Value": [
        DATA_PATH,
        len(df),
        len(X_full),
        len(X_train),
        len(X_test),
        len(keep_columns),
        ", ".join(dropped_constant) if dropped_constant else "None",
        ", ".join(dropped_too_missing) if dropped_too_missing else "None",
        REMOVE_DUPLICATES,
        int(df_model.duplicated().sum()),
        str(list(target_encoder.classes_))
    ]
})

excel_file = "CARTE_Baldness_Results.xlsx"

with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
    metrics_df.round(6).to_excel(writer, sheet_name="Overall Metrics", index=False)
    classification_df.round(6).to_excel(writer, sheet_name="Classification Report")
    cm_df.to_excel(writer, sheet_name="Confusion Matrix")
    prediction_results.to_excel(writer, sheet_name="Predictions", index=False)
    config_df.to_excel(writer, sheet_name="CARTE Config", index=False)
    run_info_df.to_excel(writer, sheet_name="Run Info", index=False)

print("Saved:", excel_file)
files.download(excel_file)

# ----------------------------------------------------------------------------
# ## 15. Optional paper-style learning-rate search
# 
# The CARTE paper reports a grid search over learning rate for CARTE. The reported grid is `[2.5, 5, 7.5] × [1e-4, 1e-3]`.
# 
# A full search is expensive because each candidate requires CARTE training. Keep it disabled unless you specifically need hyperparameter tuning for the paper.


# %% Cell 35
RUN_LR_GRID_SEARCH = False

LR_GRID = [
    2.5e-4,
    5.0e-4,
    7.5e-4,
    2.5e-3,
    5.0e-3,
    7.5e-3,
]

if RUN_LR_GRID_SEARCH:
    print("Learning-rate candidates:", LR_GRID)
    print("Implement each candidate as a separate CARTE training run and")
    print("select the learning rate using validation AUROC before final test evaluation.")
else:
    print("LR grid search disabled.")
    print("Current learning rate:", LEARNING_RATE)

# ----------------------------------------------------------------------------
# ## 16. Reproducibility record
# 
# For your paper, record the dataset version, split, random seed, CARTE package version, FastText model, pretrained checkpoint, `num_model`, learning rate, batch size, validation fraction, early-stopping patience, and final metrics.
# 
# **Do not copy the previous 99.9279% result into the paper as the result of this corrected notebook.** The preprocessing and probability handling have been corrected, so the model should be rerun.


# %% Cell 37
print("=" * 80)
print("REPRODUCIBILITY RECORD")
print("=" * 80)
print("CARTE version:", getattr(carte_ai, "__version__", "unknown"))
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Device:", DEVICE)
print("Random state:", RANDOM_STATE)
print("External test size:", TEST_SIZE)
print("FastText:", fasttext_path)
print("Pretrained checkpoint:", config_directory["pretrained_model"])
print("Number of CARTE models:", NUM_MODELS)
print("Learning rate:", LEARNING_RATE)
print("Train rows:", len(X_train))
print("Test rows:", len(X_test))
print("Features:", keep_columns)
