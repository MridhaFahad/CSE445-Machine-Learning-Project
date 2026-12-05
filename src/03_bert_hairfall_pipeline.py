# Source notebook: BERT_HairFall_Final.ipynb
# Project: From Tabular Data to Text: Comparing Machine Learning, BERT, and Lightweight LLMs for Baldness Prediction
# Generated companion script. Run in a compatible notebook/Colab environment.
# Notebook magics/shell commands are retained as comments; see the .ipynb for execution.

# ----------------------------------------------------------------------------
# # BERT Hair-Fall Prediction — Fresh Experiment
# 
# This notebook trains a **new BERT classifier** on the supplied hair-fall survey dataset.
# 
# ### Recommended preprocessing
# - Target: `Do you have hair fall problem ?`
# - Remove exact duplicate rows **before splitting**
# - Remove rows with a missing target
# - Keep missing input values as the text token `missing`
# - Exclude the respondent `Name` field
# - **No Label Encoding / One-Hot Encoding**
# - **No StandardScaler / MinMaxScaler**
# - Serialize each row into text and let the BERT tokenizer handle it
# - Stratified **70% train / 15% validation / 15% test**
# - Pretrained `bert-base-uncased` is fine-tuned on this dataset
# - No hyperparameter tuning


# %% Cell 2
# Cell 1 — Install compatible packages
# Run this cell, then RESTART the Colab runtime before running the remaining cells.

# NOTEBOOK COMMAND: !python -m pip install -q --upgrade --force-reinstall \
    "numpy==2.2.6" \
    "pandas==2.2.3" \
    "scipy==1.15.3" \
    "scikit-learn==1.7.1"

# NOTEBOOK COMMAND: !python -m pip install -q --upgrade \
    "transformers" \
    "datasets" \
    "accelerate" \
    "torch" \
    "matplotlib" \
    "seaborn" \
    "openpyxl"

# ----------------------------------------------------------------------------
# ## Important
# After Cell 1 finishes, use **Runtime → Restart session** in Colab. Then continue from Cell 2.
# 
# This prevents NumPy/Pandas binary-version conflicts.


# %% Cell 4
# Cell 2 — Imports and environment check
import os
import re
import gc
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

import sklearn
import transformers
import datasets

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
transformers.utils.logging.set_verbosity_error()
from transformers import set_seed
set_seed(SEED)

print("Python environment loaded")
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("scikit-learn:", sklearn.__version__)
print("Transformers:", transformers.__version__)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# %% Cell 5
# Cell 3 — Upload the Excel/CSV dataset
from google.colab import files

uploaded = files.upload()
uploaded_name = next(iter(uploaded))
print("Uploaded:", uploaded_name)

if uploaded_name.lower().endswith((".xlsx", ".xls")):
    df = pd.read_excel(uploaded_name)
elif uploaded_name.lower().endswith(".csv"):
    df = pd.read_csv(uploaded_name)
else:
    raise ValueError("Please upload an .xlsx, .xls, or .csv file.")

print("Original shape:", df.shape)
display(df.head())


# %% Cell 6
# Cell 4 — Identify target and inspect missing/duplicate values
TARGET = "Do you have hair fall problem ?"

if TARGET not in df.columns:
    # Small fallback for punctuation/spacing variations
    candidates = [
        c for c in df.columns
        if "hair fall problem" in str(c).lower()
        and ("do you have" in str(c).lower())
    ]
    if len(candidates) == 1:
        TARGET = candidates[0]
    else:
        raise ValueError(
            "Target column not found. Available columns:\n" +
            "\n".join(map(str, df.columns))
        )

print("Target:", TARGET)
print("\nMissing values by column:")
display(df.isna().sum().to_frame("Missing values"))

print("\nExact duplicate rows:", int(df.duplicated().sum()))
print("\nTarget distribution:")
display(df[TARGET].value_counts(dropna=False).to_frame("Count"))


# %% Cell 7
# Cell 5 — Recommended cleaning: remove exact duplicates and missing targets

before = len(df)

# Remove exact duplicate records BEFORE the train/validation/test split.
df = df.drop_duplicates().reset_index(drop=True)
duplicates_removed = before - len(df)

# Target is required for supervised learning.
before_target = len(df)
df = df.dropna(subset=[TARGET]).reset_index(drop=True)
missing_targets_removed = before_target - len(df)

print("Duplicates removed:", duplicates_removed)
print("Rows with missing target removed:", missing_targets_removed)
print("Final cleaned shape:", df.shape)

print("\nRemaining missing values:")
display(df.isna().sum().to_frame("Missing values"))


# %% Cell 8
# Cell 6 — Encode ONLY the target
# Input features remain as text; no one-hot or label encoding is applied to them.

print("Unique target values before encoding:", sorted(df[TARGET].astype(str).str.strip().unique()))

def encode_target(value):
    s = str(value).strip().lower()
    if s in {"yes", "y", "1", "true"}:
        return 1
    if s in {"no", "n", "0", "false"}:
        return 0
    return np.nan

y_encoded = df[TARGET].map(encode_target)

if y_encoded.isna().any():
    # Fallback only if the target contains exactly two unexpected labels.
    unique = sorted(df[TARGET].astype(str).str.strip().unique())
    if len(unique) != 2:
        raise ValueError(f"Target must have two classes. Found: {unique}")
    mapping = {unique[0]: 0, unique[1]: 1}
    y_encoded = df[TARGET].astype(str).str.strip().map(mapping)
    print("Fallback target mapping:", mapping)

df["label"] = y_encoded.astype(int)

print("Target mapping: No = 0, Yes = 1")
display(df["label"].value_counts().sort_index().to_frame("Count"))


# %% Cell 9
# Cell 7 — Remove target and respondent name from model inputs

NAME_COLUMN = next(
    (c for c in df.columns if str(c).strip().lower() in {"what is your name ?", "name", "what is your name"}),
    None
)

feature_cols = [c for c in df.columns if c not in {TARGET, "label"}]

# Names are identifiers and should not be used as predictive features.
if NAME_COLUMN is not None:
    feature_cols.remove(NAME_COLUMN)

X = df[feature_cols].copy()
y = df["label"].copy()

print("Name column excluded:", NAME_COLUMN)
print("Number of model features:", len(feature_cols))
print("\nFeatures:")
for c in feature_cols:
    print("-", c)


# %% Cell 10
# Cell 8 — Serialize each row as text for BERT
# Missing feature values become the literal word "missing".
# No numerical scaling and no categorical encoding are performed.

def serialize_row(row):
    parts = []
    for col in feature_cols:
        value = row[col]
        if pd.isna(value):
            value = "missing"
        else:
            value = str(value).strip()
            if value == "":
                value = "missing"
        parts.append(f"{col}: {value}")
    return "; ".join(parts)

texts = X.apply(serialize_row, axis=1).tolist()

print("Example serialized record:\n")
print(texts[0])


# %% Cell 11
# Cell 9 — Stratified 70/15/15 split

# First: 70% train, 30% temporary
X_train_text, X_temp_text, y_train, y_temp = train_test_split(
    texts,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Then: split the 30% temporary set equally into validation and test
X_val_text, X_test_text, y_val, y_test = train_test_split(
    X_temp_text,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Train:", len(X_train_text))
print("Validation:", len(X_val_text))
print("Test:", len(X_test_text))

print("\nClass distribution:")
print("Train:", np.bincount(y_train))
print("Validation:", np.bincount(y_val))
print("Test:", np.bincount(y_test))


# %% Cell 12
# Cell 10 — Convert to Hugging Face datasets

from datasets import Dataset

train_ds = Dataset.from_dict({
    "text": X_train_text,
    "label": y_train.tolist()
})

val_ds = Dataset.from_dict({
    "text": X_val_text,
    "label": y_val.tolist()
})

test_ds = Dataset.from_dict({
    "text": X_test_text,
    "label": y_test.tolist()
})

print(train_ds)
print(val_ds)
print(test_ds)


# %% Cell 13
# Cell 11 — Load pretrained BERT tokenizer

from transformers import AutoTokenizer

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 128

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_batch(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

train_tok = train_ds.map(tokenize_batch, batched=True)
val_tok = val_ds.map(tokenize_batch, batched=True)
test_tok = test_ds.map(tokenize_batch, batched=True)

train_tok = train_tok.remove_columns(["text"])
val_tok = val_tok.remove_columns(["text"])
test_tok = test_tok.remove_columns(["text"])

print(train_tok)


# %% Cell 14
# Cell 12 — Load pretrained BERT classification model

from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

print("Model:", MODEL_NAME)
print("Number of labels:", model.config.num_labels)


# %% Cell 15
# Cell 13 — Metrics

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    preds = (probs >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "roc_auc": roc_auc_score(labels, probs)
    }


# %% Cell 16
# Cell 14 — Training configuration

from transformers import TrainingArguments, EarlyStoppingCallback

OUTPUT_DIR = "./BERT_HairFall_Results"
BEST_MODEL_DIR = "./BERT_Best_HairFall_Model"

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",

    learning_rate=2e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,

    report_to="none",
    fp16=torch.cuda.is_available(),
    bf16=False,

    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,

    save_total_limit=2,
    dataloader_pin_memory=torch.cuda.is_available(),
    remove_unused_columns=True
)

print(training_args)


# %% Cell 17
# Cell 15 — Train BERT

from transformers import Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tok,
    eval_dataset=val_tok,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[
        EarlyStoppingCallback(early_stopping_patience=2)
    ]
)

train_result = trainer.train()

print("Training complete.")


# %% Cell 18
# Cell 16 — Save the BEST validation model and tokenizer

trainer.save_model(BEST_MODEL_DIR)
tokenizer.save_pretrained(BEST_MODEL_DIR)

print("Best model saved to:", BEST_MODEL_DIR)


# %% Cell 19
# Cell 17 — Final test evaluation

test_metrics = trainer.evaluate(test_tok)

print("Raw test metrics:")
for k, v in test_metrics.items():
    if isinstance(v, (float, int, np.floating, np.integer)):
        print(f"{k}: {v}")


# %% Cell 20
# Cell 18 — Test predictions and probability scores

pred_output = trainer.predict(test_tok)

test_logits = pred_output.predictions
test_prob = torch.softmax(
    torch.tensor(test_logits), dim=-1
).numpy()[:, 1]

test_pred = (test_prob >= 0.5).astype(int)
test_true = np.asarray(y_test)

accuracy = accuracy_score(test_true, test_pred)
precision = precision_score(test_true, test_pred, zero_division=0)
recall = recall_score(test_true, test_pred, zero_division=0)
f1 = f1_score(test_true, test_pred, zero_division=0)
roc_auc = roc_auc_score(test_true, test_prob)

results = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
    "Score": [accuracy, precision, recall, f1, roc_auc]
})

display(results.style.format({"Score": "{:.4f}"}))


# %% Cell 21
# Cell 19 — Classification report

print(classification_report(
    test_true,
    test_pred,
    target_names=["No hair fall", "Hair fall"],
    digits=4,
    zero_division=0
))


# %% Cell 22
# Cell 20 — Confusion matrix

cm = confusion_matrix(test_true, test_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=["No hair fall", "Hair fall"],
    yticklabels=["No hair fall", "Hair fall"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("BERT — Test Confusion Matrix")
plt.tight_layout()
plt.show()


# %% Cell 23
# Cell 21 — ROC curve

fpr, tpr, thresholds = roc_curve(test_true, test_prob)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("BERT — Test ROC Curve")
plt.legend()
plt.tight_layout()
plt.show()


# %% Cell 24
# Cell 22 — Save test predictions

test_predictions = pd.DataFrame({
    "text": X_test_text,
    "Actual": test_true,
    "Predicted": test_pred,
    "Probability_HairFall": test_prob
})

pred_path = "BERT_New_HairFall_Test_Predictions.csv"
test_predictions.to_csv(pred_path, index=False)

print("Saved:", pred_path)
display(test_predictions.head(10))


# %% Cell 25
# Cell 23 — Save metrics to Excel

metrics_path = "BERT_New_HairFall_Metrics.xlsx"

with pd.ExcelWriter(metrics_path, engine="openpyxl") as writer:
    results.to_excel(writer, sheet_name="Metrics", index=False)

    report_dict = classification_report(
        test_true,
        test_pred,
        target_names=["No hair fall", "Hair fall"],
        output_dict=True,
        zero_division=0
    )
    pd.DataFrame(report_dict).transpose().to_excel(
        writer,
        sheet_name="Classification_Report"
    )

    pd.DataFrame(
        cm,
        index=["Actual_No", "Actual_Yes"],
        columns=["Pred_No", "Pred_Yes"]
    ).to_excel(writer, sheet_name="Confusion_Matrix")

print("Saved:", metrics_path)


# %% Cell 26
# Cell 24 — Zip the best BERT model

import shutil

zip_path = shutil.make_archive(
    "BERT_Best_HairFall_Model",
    "zip",
    BEST_MODEL_DIR
)

print("Saved:", zip_path)

# ----------------------------------------------------------------------------
# ## Final experiment summary
# 
# **Target:** `Do you have hair fall problem ?`
# 
# **Target encoding:**
# - No → 0
# - Yes → 1
# 
# **Input preprocessing:**
# - Exact duplicate rows removed before splitting
# - Missing target rows removed
# - Missing feature values represented as `missing`
# - Name/identifier column excluded
# - Categorical features are kept as text
# - No one-hot encoding
# - No label encoding of input features
# - No feature scaling
# 
# **Model:** pretrained `bert-base-uncased` fine-tuned on the new hair-fall dataset.
# 
# **Split:** stratified 70% train / 15% validation / 15% test.
# 
# **Evaluation:** Accuracy, Precision, Recall, F1-score, ROC-AUC, classification report, confusion matrix, and ROC curve.
# 
# **Saved files:**
# - `BERT_New_HairFall_Test_Predictions.csv`
# - `BERT_New_HairFall_Metrics.xlsx`
# - `BERT_Best_HairFall_Model.zip`
