# Source notebook: BERT_New_Hair_Fall_Dataset_Fresh_Colab.ipynb
# Project: From Tabular Data to Text: Comparing Machine Learning, BERT, and Lightweight LLMs for Baldness Prediction
# Generated companion script. Run in a compatible notebook/Colab environment.
# Notebook magics/shell commands are retained as comments; see the .ipynb for execution.

# ----------------------------------------------------------------------------
# # BERT Hair-Fall Prediction — Fresh Google Colab Notebook
# 
# This notebook trains **BERT from scratch on the new hair-fall survey dataset**.
# 
# ### Dataset structure used
# The new dataset contains 13 columns, including:
# - Name
# - Age
# - Gender
# - Do you have hair fall problem?
# - Family hair-fall/baldness history
# - Chronic illness
# - Staying up late
# - Sleep disturbance
# - Water as a possible cause
# - Chemicals/hair gel/color
# - Anemia
# - Stress
# - Food habit
# 
# The prediction target is:
# **Do you have hair fall problem?**
# 
# ### Method
# - BERT: `bert-base-uncased`
# - Text serialization of tabular rows
# - Stratified train/test split
# - No data leakage from the test set
# - Tokenization with BERT tokenizer
# - Accuracy, Precision, Recall, F1, ROC-AUC
# - Classification report
# - Confusion matrix
# - ROC curve
# - Saves the trained BEST model/checkpoint
# - Saves predictions and metrics
# 
# This is a **new BERT experiment on the new dataset**, not external testing of the previous Baldness model.


# %% Cell 2
# ============================================================
# CELL 1 — INSTALL
# ============================================================
# Run in a fresh Google Colab runtime.
# After installation, restart the runtime before Cell 2.

# NOTEBOOK COMMAND: !python -m pip install -q --upgrade \
    "numpy==2.2.6" \
    "pandas==2.2.3" \
    "scipy==1.15.3" \
    "scikit-learn==1.7.1"

# NOTEBOOK COMMAND: !python -m pip install -q --upgrade \
    "transformers>=4.45,<5" \
    "datasets>=2.20,<4" \
    "accelerate>=0.34" \
    "torch" \
    "matplotlib" \
    "seaborn" \
    "openpyxl"


# %% Cell 3
# ============================================================
# CELL 2 — IMPORTS / ENVIRONMENT CHECK
# ============================================================

import os
import sys
import time
import random
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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

import transformers
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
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
print("Scikit-learn:", sklearn.__version__)
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Selected device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# %% Cell 4
# ============================================================
# CELL 3 — UPLOAD NEW DATASET
# ============================================================

from google.colab import files

uploaded = files.upload()

csv_files = [
    name for name in uploaded.keys()
    if name.lower().endswith(".csv")
]

excel_files = [
    name for name in uploaded.keys()
    if name.lower().endswith((".xlsx", ".xls"))
]

if csv_files:
    DATA_FILE = csv_files[0]
    df = pd.read_csv(DATA_FILE)
elif excel_files:
    DATA_FILE = excel_files[0]
    df = pd.read_excel(DATA_FILE)
else:
    raise FileNotFoundError(
        "Please upload a CSV or Excel dataset."
    )

print("Selected file:", DATA_FILE)
print("Dataset shape:", df.shape)

display(df.head())


# %% Cell 5
# ============================================================
# CELL 4 — DATA INSPECTION
# ============================================================

print("Columns:")
for i, col in enumerate(df.columns):
    print(f"{i}: {col}")

print("\nData types:")
display(df.dtypes)

print("\nMissing values:")
display(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())


# %% Cell 6
# ============================================================
# CELL 5 — TARGET COLUMN
# ============================================================
# Expected target:
# "Do you have hair fall problem?"
#
# The code also accepts small spelling/punctuation differences.

TARGET_CANDIDATES = [
    "Do you have hair fall problem?",
    "Do you have hair fall problem ?",
    "Do you have hair fall problem",
    "Do you have hair fall problem ? ",
]

TARGET = next(
    (c for c in TARGET_CANDIDATES if c in df.columns),
    None
)

if TARGET is None:
    # Normalize spaces and punctuation for matching.
    normalized = {
        str(c).strip().lower().replace(" ?", "?")
        for c in df.columns
    }

    for c in df.columns:
        n = str(c).strip().lower().replace(" ?", "?")
        if "do you have hair fall problem" in n:
            TARGET = c
            break

if TARGET is None:
    raise ValueError(
        "Could not find the hair-fall target column.\n"
        "Available columns:\n"
        + "\n".join(map(str, df.columns))
    )

print("Target column:", TARGET)
print("\nTarget distribution:")
display(df[TARGET].value_counts(dropna=False))


# %% Cell 7
# ============================================================
# CELL 6 — REMOVE MISSING TARGET ROWS
# ============================================================

before = len(df)

df = df.dropna(subset=[TARGET]).copy()

after = len(df)

print("Rows before:", before)
print("Rows after:", after)
print("Rows removed because target was missing:", before - after)


# %% Cell 8
# ============================================================
# CELL 7 — ENCODE BINARY TARGET
# ============================================================

target_values = list(pd.unique(df[TARGET]))

if len(target_values) != 2:
    raise ValueError(
        f"Expected exactly 2 target classes, found {len(target_values)}: "
        f"{target_values}"
    )

# Normalize common Yes/No variants.
def normalize_target_value(x):
    s = str(x).strip().lower()
    if s in {"yes", "y", "1", "true"}:
        return 1
    if s in {"no", "n", "0", "false"}:
        return 0
    return None

normalized_target = df[TARGET].map(normalize_target_value)

if normalized_target.notna().all() and set(normalized_target.unique()) == {0, 1}:
    y = normalized_target.astype(int)
    target_mapping = {"No": 0, "Yes": 1}
else:
    ordered = sorted(target_values, key=lambda x: str(x))
    target_mapping = {
        ordered[0]: 0,
        ordered[1]: 1
    }
    y = df[TARGET].map(target_mapping).astype(int)

print("Target mapping:", target_mapping)
print("\nEncoded target distribution:")
display(y.value_counts().sort_index())


# %% Cell 9
# ============================================================
# CELL 8 — PREPARE FEATURES
# ============================================================
# The target and Name are excluded from model inputs.
# Name is excluded because it is an identifier and should not
# be used as a predictive feature.

DROP_COLUMNS = [TARGET]

if "Name" in df.columns:
    DROP_COLUMNS.append("Name")

X = df.drop(columns=DROP_COLUMNS).copy()

print("Features used by BERT:")
for col in X.columns:
    print("-", col)

print("\nNumber of input features:", X.shape[1])


# %% Cell 10
# ============================================================
# CELL 9 — CONVERT ALL FEATURES TO CLEAN TEXT
# ============================================================
# BERT receives each tabular row as a natural-language-like
# serialization.
#
# Example:
# Age: 25; Gender: Male; Stress: High; Anemia: No; ...

def clean_value(value):
    if pd.isna(value):
        return "missing"
    return str(value).strip()

def serialize_row(row):
    parts = []
    for col in X.columns:
        parts.append(f"{col}: {clean_value(row[col])}")
    return "; ".join(parts)

texts = X.apply(serialize_row, axis=1).tolist()

print("Example serialized rows:\n")
for text in texts[:3]:
    print(text)
    print()


# %% Cell 11
# ============================================================
# CELL 10 — STRATIFIED TRAIN / VALIDATION / TEST SPLIT
# ============================================================
# 70% train, 15% validation, 15% test.
#
# The test set is kept untouched until final evaluation.
# Validation is used only for selecting the best checkpoint.

indices = np.arange(len(df))

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=SEED,
    stratify=y,
)

temp_y = y.iloc[temp_idx]

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_y,
)

train_texts = [texts[i] for i in train_idx]
val_texts = [texts[i] for i in val_idx]
test_texts = [texts[i] for i in test_idx]

y_train = y.iloc[train_idx].reset_index(drop=True)
y_val = y.iloc[val_idx].reset_index(drop=True)
y_test = y.iloc[test_idx].reset_index(drop=True)

print("Training samples:", len(train_texts))
print("Validation samples:", len(val_texts))
print("Testing samples:", len(test_texts))

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nValidation class distribution:")
print(y_val.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())


# %% Cell 12
# ============================================================
# CELL 11 — HUGGING FACE DATASETS
# ============================================================

from datasets import Dataset

train_dataset = Dataset.from_dict({
    "text": train_texts,
    "labels": y_train.tolist(),
})

val_dataset = Dataset.from_dict({
    "text": val_texts,
    "labels": y_val.tolist(),
})

test_dataset = Dataset.from_dict({
    "text": test_texts,
    "labels": y_test.tolist(),
})

print(train_dataset)
print(val_dataset)
print(test_dataset)


# %% Cell 13
# ============================================================
# CELL 12 — LOAD BERT TOKENIZER
# ============================================================

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 128

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Tokenizer:", MODEL_NAME)
print("Maximum sequence length:", MAX_LENGTH)


# %% Cell 14
# ============================================================
# CELL 13 — TOKENIZE
# ============================================================

def tokenize_batch(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

train_tokenized = train_dataset.map(
    tokenize_batch,
    batched=True,
    remove_columns=["text"],
)

val_tokenized = val_dataset.map(
    tokenize_batch,
    batched=True,
    remove_columns=["text"],
)

test_tokenized = test_dataset.map(
    tokenize_batch,
    batched=True,
    remove_columns=["text"],
)

print(train_tokenized)


# %% Cell 15
# ============================================================
# CELL 14 — LOAD PRETRAINED BERT BASE MODEL
# ============================================================
# BERT starts from the official pretrained bert-base-uncased
# weights and is fine-tuned on this new dataset.

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={
        0: "No Hair Fall",
        1: "Hair Fall",
    },
    label2id={
        "No Hair Fall": 0,
        "Hair Fall": 1,
    },
)

print("Loaded:", MODEL_NAME)
print("Parameters:", sum(p.numel() for p in model.parameters()))


# %% Cell 16
# ============================================================
# CELL 15 — METRIC FUNCTION
# ============================================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred

    probabilities = torch.softmax(
        torch.tensor(logits),
        dim=1
    ).numpy()

    predictions = np.argmax(probabilities, axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "recall": recall_score(
            labels, predictions, zero_division=0
        ),
        "f1": f1_score(
            labels, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            labels, probabilities[:, 1]
        ),
    }


# %% Cell 17
# ============================================================
# CELL 16 — TRAINING CONFIGURATION
# ============================================================
# This is a straightforward BERT fine-tuning experiment.
#
# No hyperparameter search is performed.
# The best checkpoint is selected using validation F1.

OUTPUT_DIR = "./bert_hairfall_best"

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    num_train_epochs=3,

    per_device_train_batch_size=4,
    per_device_eval_batch_size=8,

    learning_rate=2e-5,
    weight_decay=0.01,

    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",

    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,

    save_total_limit=2,

    report_to="none",

    fp16=torch.cuda.is_available(),

    seed=SEED,
    data_seed=SEED,

    remove_unused_columns=True,
)

print(training_args)


# %% Cell 18
# ============================================================
# CELL 17 — TRAIN BERT
# ============================================================

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=2
        )
    ],
)

start_time = time.time()

train_result = trainer.train()

training_time = time.time() - start_time

print("\nTraining completed.")
print(f"Training time: {training_time:.2f} seconds")
print(f"Training time: {training_time/60:.2f} minutes")


# %% Cell 19
# ============================================================
# CELL 18 — SAVE BEST MODEL
# ============================================================

BEST_MODEL_DIR = "./BERT_Best_HairFall_Model"

trainer.save_model(BEST_MODEL_DIR)
tokenizer.save_pretrained(BEST_MODEL_DIR)

print("Best model saved to:")
print(BEST_MODEL_DIR)

print("\nSaved files:")
for name in sorted(os.listdir(BEST_MODEL_DIR)):
    print("-", name)


# %% Cell 20
# ============================================================
# CELL 19 — VALIDATION RESULTS
# ============================================================

validation_results = trainer.evaluate(
    eval_dataset=val_tokenized
)

print("Validation results:")
for key, value in validation_results.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")


# %% Cell 21
# ============================================================
# CELL 20 — FINAL TEST PREDICTIONS
# ============================================================

start_time = time.time()

test_output = trainer.predict(test_tokenized)

prediction_time = time.time() - start_time

logits = test_output.predictions

probabilities = torch.softmax(
    torch.tensor(logits),
    dim=1
).numpy()

y_prob = probabilities[:, 1]
y_pred = np.argmax(probabilities, axis=1)

print("Test samples:", len(y_test))
print("Predictions:", len(y_pred))
print("Probability shape:", probabilities.shape)
print(f"Prediction time: {prediction_time:.2f} seconds")


# %% Cell 22
# ============================================================
# CELL 21 — FINAL TEST METRICS
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_prob
)

print("=" * 55)
print("BERT — NEW HAIR-FALL DATASET TEST PERFORMANCE")
print("=" * 55)
print(f"Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall   : {recall:.4f} ({recall*100:.2f}%)")
print(f"F1-score : {f1:.4f} ({f1*100:.2f}%)")
print(f"ROC-AUC  : {roc_auc:.4f} ({roc_auc*100:.2f}%)")
print("=" * 55)


# %% Cell 23
# ============================================================
# CELL 22 — CLASSIFICATION REPORT
# ============================================================

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["No Hair Fall", "Hair Fall"],
        digits=4,
        zero_division=0,
    )
)


# %% Cell 24
# ============================================================
# CELL 23 — CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=["No Hair Fall", "Hair Fall"],
    yticklabels=["No Hair Fall", "Hair Fall"],
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("BERT Confusion Matrix — New Hair-Fall Dataset")
plt.tight_layout()
plt.show()


# %% Cell 25
# ============================================================
# CELL 24 — ROC CURVE
# ============================================================

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_prob
)

plt.figure(figsize=(7, 6))

plt.plot(
    fpr,
    tpr,
    label=f"BERT (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("BERT ROC Curve — New Hair-Fall Dataset")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# %% Cell 26
# ============================================================
# CELL 25 — SAVE TEST PREDICTIONS
# ============================================================

test_original = df.iloc[test_idx].copy()

prediction_df = test_original.reset_index(drop=True)

prediction_df["Actual_Label"] = y_test.values
prediction_df["Predicted_Label"] = y_pred
prediction_df["Probability_No_Hair_Fall"] = probabilities[:, 0]
prediction_df["Probability_Hair_Fall"] = probabilities[:, 1]

PREDICTION_FILE = "BERT_New_HairFall_Test_Predictions.csv"

prediction_df.to_csv(
    PREDICTION_FILE,
    index=False
)

print("Saved:", PREDICTION_FILE)
display(prediction_df.head(10))


# %% Cell 27
# ============================================================
# CELL 26 — SAVE METRICS TO EXCEL
# ============================================================

metrics_df = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "Training Time (seconds)",
        "Prediction Time (seconds)",
        "Training Samples",
        "Validation Samples",
        "Testing Samples",
        "Number of Features",
        "Model",
        "Base Model",
        "Max Sequence Length",
        "Learning Rate",
        "Batch Size",
        "Epochs",
    ],
    "Value": [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc,
        training_time,
        prediction_time,
        len(train_texts),
        len(val_texts),
        len(test_texts),
        X.shape[1],
        "BERT",
        MODEL_NAME,
        MAX_LENGTH,
        2e-5,
        4,
        3,
    ]
})

METRICS_FILE = "BERT_New_HairFall_Metrics.xlsx"

with pd.ExcelWriter(
    METRICS_FILE,
    engine="openpyxl"
) as writer:

    metrics_df.to_excel(
        writer,
        sheet_name="Metrics",
        index=False
    )

    pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    ).to_excel(
        writer,
        sheet_name="Confusion_Matrix"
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
display(metrics_df)


# %% Cell 28
# ============================================================
# CELL 27 — FINAL SUMMARY
# ============================================================

summary = pd.DataFrame({
    "Setting": [
        "Task",
        "Model",
        "Base Model",
        "Dataset",
        "Target",
        "Train Split",
        "Validation Split",
        "Test Split",
        "Random Seed",
        "Manual One-Hot Encoding",
        "Manual Scaling",
        "SMOTE",
        "Hyperparameter Tuning",
        "Max Sequence Length",
        "Learning Rate",
        "Batch Size",
        "Best Model Selection",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
    ],
    "Value": [
        "Binary hair-fall classification",
        "BERT",
        MODEL_NAME,
        DATA_FILE,
        TARGET,
        "70%",
        "15%",
        "15%",
        SEED,
        "No",
        "No",
        "No",
        "No",
        MAX_LENGTH,
        2e-5,
        4,
        "Validation F1",
        accuracy,
        precision,
        recall,
        f1,
        roc_auc,
    ]
})

display(summary)


# %% Cell 29
# ============================================================
# CELL 28 — DOWNLOAD OUTPUT FILES
# ============================================================

from google.colab import files

print("Downloading predictions...")
files.download(PREDICTION_FILE)

print("Downloading metrics...")
files.download(METRICS_FILE)

# Zip the best model directory for convenient download.
import shutil

MODEL_ZIP = shutil.make_archive(
    "BERT_Best_HairFall_Model",
    "zip",
    BEST_MODEL_DIR
)

print("Downloading best BERT model...")
files.download(MODEL_ZIP)
