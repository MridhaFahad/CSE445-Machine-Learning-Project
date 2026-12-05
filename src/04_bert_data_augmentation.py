# Source notebook: BERT_Data_Augmentation_FIXED_Original_99_93_Pipeline.ipynb
# Project: From Tabular Data to Text: Comparing Machine Learning, BERT, and Lightweight LLMs for Baldness Prediction
# Generated companion script. Run in a compatible notebook/Colab environment.
# Notebook magics/shell commands are retained as comments; see the .ipynb for execution.

# ----------------------------------------------------------------------------
# # BERT Data Augmentation — FIXED Original BERT Pipeline
# 
# This notebook is corrected to preserve the **same BERT pipeline that produced the
# 99.93% BERT result in the original uploaded notebook**.
# 
# ## Critical point
# 
# For the original BERT experiment, the input to BERT is created from the
# **original `X_train` / `X_test` rows by row serialization**. The ML
# imputation/encoding/scaling pipeline is NOT inserted into the BERT baseline.
# 
# Therefore, this notebook does **not** scale, one-hot encode, or reconstruct
# the BERT input.
# 
# ## Experiments
# 
# 1. None (Baseline)
# 2. Random Oversampling
# 3. SMOTE
# 4. ADASYN
# 
# The test set is fixed once and is never augmented.
# 
# For SMOTE and ADASYN, TF-IDF is used only as the numerical representation
# needed by those algorithms. The resulting synthetic training examples are
# converted back to text before entering BERT.
# 
# ## Baseline BERT settings copied from the original notebook
# 
# - Model: `bert-base-uncased`
# - Max sequence length: `128`
# - Learning rate: `2e-5`
# - Training batch size: `4`
# - Evaluation batch size: `8`
# - Epochs: `2`
# - Weight decay: `0.01`
# - FP16: `False`
# - BF16: `False`
# - Weighted Precision / Recall / F1
# 
# **Do not change these settings if you want the baseline experiment to remain
# the same as the original pipeline.**
# 
# The original notebook reports BERT at 99.93% Accuracy, Precision, Recall and
# F1-Score. The exact decimal value is not guaranteed on every rerun because
# neural-network training can vary across runtime/software/hardware, but this
# notebook keeps the original pipeline rather than changing the representation.


# %% Cell 2
# ============================================================
# 1. INSTALL REQUIRED LIBRARIES
# ============================================================

# NOTEBOOK COMMAND: !pip -q install -U transformers datasets accelerate imbalanced-learn scikit-learn openpyxl


# %% Cell 3
# ============================================================
# 2. IMPORT LIBRARIES
# ============================================================

import os
import gc
import warnings
import random

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from IPython.display import display

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from imblearn.over_sampling import (
    RandomOverSampler,
    SMOTE,
    ADASYN
)

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# %% Cell 4
# ============================================================
# 3. LOAD THE SAME DATASET
# ============================================================

DATA_PATH = "baldness_dataset.csv"

if not os.path.exists(DATA_PATH):
    from google.colab import files

    print(f"'{DATA_PATH}' was not found.")
    print("Please upload the same dataset used by the original notebook.")

    uploaded = files.upload()

    if DATA_PATH not in uploaded:
        csv_files = [
            name for name in uploaded
            if name.lower().endswith(".csv")
        ]

        if not csv_files:
            raise FileNotFoundError(
                "No CSV file was uploaded."
            )

        DATA_PATH = csv_files[0]

df = pd.read_csv(DATA_PATH)

# Same as the original notebook.
if "Id" in df.columns:
    df = df.drop(columns=["Id"])

if "Baldness" not in df.columns:
    raise ValueError(
        "Target column 'Baldness' was not found."
    )

print("Dataset shape:", df.shape)
display(df.head())


# %% Cell 5
# ============================================================
# 4. DEFINE X AND y
# ============================================================

# Same structure as the original notebook.
X = df.drop(
    columns=["Baldness"]
).copy()

y = df["Baldness"].copy()

print("Feature shape:", X.shape)
print("Target shape :", y.shape)

print("\nTarget distribution:")
print(
    y.value_counts(
        dropna=False
    ).sort_index()
)


# %% Cell 6
# ============================================================
# 5. SAME TRAIN / TEST SPLIT AS ORIGINAL BERT PIPELINE
# ============================================================

RANDOM_STATE = 42

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=RANDOM_STATE
)

print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)


# %% Cell 7
# ============================================================
# 6. ORIGINAL BERT ROW SERIALIZATION
# ============================================================
# This is the important part.
#
# The original BERT experiment serializes X_train/X_test directly.
# Missing values become "Unknown".
#
# DO NOT add StandardScaler, OneHotEncoder, or imputation here.
# ============================================================

def serialize_rows(X):

    if isinstance(X, pd.DataFrame):

        serialized = X.apply(
            lambda row:
            "; ".join(
                [
                    f"{column}: {row[column]}"
                    for column in X.columns
                ]
            ),
            axis=1
        )

    elif isinstance(X, pd.Series):

        serialized = X.astype(str)

    else:

        X_df = pd.DataFrame(X)

        serialized = X_df.apply(
            lambda row:
            "; ".join(
                [
                    f"{column}: {row[column]}"
                    for column in X_df.columns
                ]
            ),
            axis=1
        )

    return serialized.astype(str).tolist()


X_train_text = serialize_rows(X_train)
X_test_text = serialize_rows(X_test)

y_train_np = np.asarray(y_train).astype(int)
y_test_np = np.asarray(y_test).astype(int)

print("Example serialized training row:")
print(X_train_text[0])

print("\nTraining text rows:", len(X_train_text))
print("Testing text rows :", len(X_test_text))


# %% Cell 8
# ============================================================
# 7. BERT SETTINGS — EXACT ORIGINAL SETTINGS
# ============================================================

MODEL_NAME = "bert-base-uncased"

MAX_LENGTH = 128

LEARNING_RATE = 2e-5

TRAIN_BATCH_SIZE = 4

EVAL_BATCH_SIZE = 8

EPOCHS = 2

WEIGHT_DECAY = 0.01

print("MODEL_NAME       :", MODEL_NAME)
print("MAX_LENGTH       :", MAX_LENGTH)
print("LEARNING_RATE    :", LEARNING_RATE)
print("TRAIN_BATCH_SIZE :", TRAIN_BATCH_SIZE)
print("EVAL_BATCH_SIZE  :", EVAL_BATCH_SIZE)
print("EPOCHS           :", EPOCHS)
print("WEIGHT_DECAY     :", WEIGHT_DECAY)


# %% Cell 9
# ============================================================
# 8. BERT METRICS — EXACT ORIGINAL METRIC DEFINITION
# ============================================================

def transformer_metrics(eval_pred):

    predictions, labels = eval_pred

    predictions = np.argmax(
        predictions,
        axis=1
    )

    return {
        "accuracy":
            accuracy_score(
                labels,
                predictions
            ),

        "precision":
            precision_score(
                labels,
                predictions,
                average="weighted",
                zero_division=0
            ),

        "recall":
            recall_score(
                labels,
                predictions,
                average="weighted",
                zero_division=0
            ),

        "f1":
            f1_score(
                labels,
                predictions,
                average="weighted",
                zero_division=0
            )
    }


# %% Cell 10
# ============================================================
# 9. TOKENIZER / DATASET HELPERS
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


def make_tokenized_dataset(texts, labels):

    data = Dataset.from_dict({
        "text": list(texts),
        "label": list(labels)
    })

    def tokenize_function(examples):

        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_LENGTH
        )

    tokenized = data.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"]
    )

    return tokenized


# The test dataset is created ONCE and never augmented.
tokenized_test = make_tokenized_dataset(
    X_test_text,
    y_test_np
)

print("Test dataset:", len(tokenized_test))


# %% Cell 11
# ============================================================
# 10. AUGMENTATION PREPARATION
# ============================================================
# Baseline is NOT touched.
#
# Random Oversampling:
#   duplicates real minority-class training examples.
#
# SMOTE / ADASYN:
#   require numerical vectors, so TF-IDF is fitted ONLY on the
#   training text. Synthetic vectors are converted to text.
#
# Test data is never used here.
# ============================================================

augmentation_methods = [
    "None (Baseline)",
    "Random Oversampling",
    "SMOTE",
    "ADASYN"
]

tfidf = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=300
)

X_train_tfidf = tfidf.fit_transform(
    X_train_text
)

tfidf_terms = np.asarray(
    tfidf.get_feature_names_out()
)

print("TF-IDF training shape:", X_train_tfidf.shape)


# %% Cell 12
# ============================================================
# 11. BUILD AUGMENTED TRAINING TEXT
# ============================================================

def synthetic_vector_to_text(
    vector,
    top_k=50
):

    values = vector.toarray().ravel()

    nonzero = np.flatnonzero(
        values
    )

    if len(nonzero) == 0:
        return "Unknown"

    ranked = nonzero[
        np.argsort(
            values[nonzero]
        )[::-1]
    ]

    ranked = ranked[:top_k]

    return " ".join(
        tfidf_terms[ranked]
    )


def build_training_data(
    method_name
):

    # --------------------------------------------------------
    # BASELINE
    # --------------------------------------------------------
    # EXACTLY the original training text.
    if method_name == "None (Baseline)":

        return (
            list(X_train_text),
            list(y_train_np)
        )

    # --------------------------------------------------------
    # RANDOM OVERSAMPLING
    # --------------------------------------------------------

    if method_name == "Random Oversampling":

        sampler = RandomOverSampler(
            random_state=RANDOM_STATE
        )

        indices, labels = sampler.fit_resample(
            np.arange(
                len(X_train_text)
            ).reshape(-1, 1),
            y_train_np
        )

        texts = [
            X_train_text[int(index)]
            for index in indices.ravel()
        ]

        return (
            texts,
            labels.astype(int).tolist()
        )

    # --------------------------------------------------------
    # SMOTE / ADASYN
    # --------------------------------------------------------

    class_counts = pd.Series(
        y_train_np
    ).value_counts()

    min_count = int(
        class_counts.min()
    )

    if min_count < 2:
        raise ValueError(
            f"{method_name} requires at least "
            "2 samples in the minority class."
        )

    n_neighbors = min(
        5,
        min_count - 1
    )

    if method_name == "SMOTE":

        sampler = SMOTE(
            random_state=RANDOM_STATE,
            k_neighbors=n_neighbors
        )

    elif method_name == "ADASYN":

        sampler = ADASYN(
            random_state=RANDOM_STATE,
            n_neighbors=n_neighbors
        )

    else:

        raise ValueError(
            f"Unknown method: {method_name}"
        )

    X_resampled, y_resampled = sampler.fit_resample(
        X_train_tfidf,
        y_train_np
    )

    # Preserve every original training text.
    texts = list(X_train_text)

    # Convert ONLY synthetic rows into additional text.
    for i in range(
        len(X_train_text),
        X_resampled.shape[0]
    ):

        synthetic_text = synthetic_vector_to_text(
            X_resampled[i]
        )

        texts.append(
            synthetic_text
        )

    return (
        texts,
        y_resampled.astype(int).tolist()
    )


augmented_training_data = {}

for method in augmentation_methods:

    texts, labels = build_training_data(
        method
    )

    augmented_training_data[method] = {
        "text": texts,
        "label": labels
    }

    print(
        f"{method}: {len(labels)} training samples"
    )


# %% Cell 13
# ============================================================
# 12. VERIFY AUGMENTATION DATA
# ============================================================

verification = []

for method in augmentation_methods:

    labels = np.asarray(
        augmented_training_data[method]["label"]
    )

    counts = (
        pd.Series(labels)
        .value_counts()
        .sort_index()
        .to_dict()
    )

    verification.append({
        "Augmentation Technique": method,
        "Training Samples": len(labels),
        "Class Distribution": str(counts)
    })

verification_df = pd.DataFrame(
    verification
)

display(verification_df)


# %% Cell 14
# ============================================================
# 13. TRAIN ONE BERT EXPERIMENT
# ============================================================

training_histories = {}

baseline_predictions = None
baseline_true_labels = None


def train_bert_experiment(
    augmentation_name,
    training_data
):

    global baseline_predictions
    global baseline_true_labels

    print("\n")
    print("=" * 90)
    print(
        f"TRAINING: BERT + {augmentation_name}"
    )
    print("=" * 90)

    train_dataset = make_tokenized_dataset(
        training_data["text"],
        training_data["label"]
    )

    # Same model initialization used by original notebook.
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    # Same TrainingArguments used by original notebook.
    training_args = TrainingArguments(

        output_dir=(
            "./results_"
            + augmentation_name.replace(
                " ",
                "_"
            )
        ),

        eval_strategy="epoch",

        save_strategy="no",

        logging_strategy="epoch",

        learning_rate=LEARNING_RATE,

        per_device_train_batch_size=TRAIN_BATCH_SIZE,

        per_device_eval_batch_size=EVAL_BATCH_SIZE,

        num_train_epochs=EPOCHS,

        weight_decay=WEIGHT_DECAY,

        report_to="none",

        fp16=False,

        bf16=False,

        dataloader_pin_memory=True,

        remove_unused_columns=True,

        load_best_model_at_end=False
    )

    trainer = Trainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=tokenized_test,

        processing_class=tokenizer,

        data_collator=data_collator,

        compute_metrics=transformer_metrics
    )

    trainer.train()

    # Store epoch history for the baseline graphs.
    training_histories[
        augmentation_name
    ] = pd.DataFrame(
        trainer.state.log_history
    )

    evaluation = trainer.evaluate()

    accuracy = (
        evaluation["eval_accuracy"]
        * 100
    )

    precision = (
        evaluation["eval_precision"]
        * 100
    )

    recall = (
        evaluation["eval_recall"]
        * 100
    )

    f1 = (
        evaluation["eval_f1"]
        * 100
    )

    print("\nRESULT:")
    print(
        f"Accuracy : {accuracy:.2f}%"
    )
    print(
        f"Precision: {precision:.2f}%"
    )
    print(
        f"Recall   : {recall:.2f}%"
    )
    print(
        f"F1-Score : {f1:.2f}%"
    )

    # Save predictions ONLY for the baseline confusion matrix.
    if augmentation_name == "None (Baseline)":

        prediction_output = trainer.predict(
            tokenized_test
        )

        baseline_predictions = np.argmax(
            prediction_output.predictions,
            axis=1
        )

        baseline_true_labels = np.asarray(
            y_test_np
        )

    result = {
        "Augmentation Technique":
            augmentation_name,

        "Accuracy":
            accuracy,

        "Precision":
            precision,

        "Recall":
            recall,

        "F1-Score":
            f1
    }

    del trainer
    del model
    del train_dataset

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


# %% Cell 15
# ============================================================
# 14. RUN THE FOUR EXPERIMENTS
# ============================================================

results = []

for method in augmentation_methods:

    result = train_bert_experiment(
        method,
        augmented_training_data[method]
    )

    results.append(
        result
    )

print("\nAll experiments completed.")


# %% Cell 16
# ============================================================
# 15. FINAL RESULTS — ONLY REQUESTED COLUMNS
# ============================================================

final_results = pd.DataFrame(
    results
)[
    [
        "Augmentation Technique",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score"
    ]
].copy()

display(
    final_results.style.format({
        "Accuracy": "{:.2f}%",
        "Precision": "{:.2f}%",
        "Recall": "{:.2f}%",
        "F1-Score": "{:.2f}%"
    })
)

final_results.to_csv(
    "BERT_Data_Augmentation_Final_Results.csv",
    index=False
)

final_results.to_excel(
    "BERT_Data_Augmentation_Final_Results.xlsx",
    index=False
)

# ----------------------------------------------------------------------------
# # Baseline BERT — Requested Figures
# 
# These figures use **None (Baseline)** only.


# %% Cell 18
# ============================================================
# 16. BERT FINE-TUNED MODEL — VALIDATION METRICS vs EPOCH
# BASELINE ONLY
# ============================================================

history = training_histories[
    "None (Baseline)"
].copy()

validation_history = history[
    history["eval_loss"].notna()
].copy()

plt.figure(figsize=(8, 5))

plt.plot(
    validation_history["epoch"],
    validation_history["eval_accuracy"],
    marker="o",
    label="Accuracy"
)

plt.plot(
    validation_history["epoch"],
    validation_history["eval_precision"],
    marker="o",
    label="Precision"
)

plt.plot(
    validation_history["epoch"],
    validation_history["eval_recall"],
    marker="o",
    label="Recall"
)

plt.plot(
    validation_history["epoch"],
    validation_history["eval_f1"],
    marker="o",
    label="F1-Score"
)

plt.xlabel("Epoch")
plt.ylabel("Validation Score")

plt.title(
    "BERT Fine-Tuned Model — Validation Metrics vs Epoch"
)

plt.ylim(0, 1.05)

plt.xticks(
    sorted(
        validation_history["epoch"].unique()
    )
)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# %% Cell 19
# ============================================================
# 17. BERT FINE-TUNED MODEL — TRAINING vs VALIDATION LOSS
# BASELINE ONLY
# ============================================================

history = training_histories[
    "None (Baseline)"
].copy()

training_history = history[
    history["loss"].notna()
][
    ["epoch", "loss"]
].copy()

validation_history = history[
    history["eval_loss"].notna()
][
    ["epoch", "eval_loss"]
].copy()

plt.figure(figsize=(8, 5))

plt.plot(
    training_history["epoch"],
    training_history["loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    validation_history["epoch"],
    validation_history["eval_loss"],
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title(
    "BERT Fine-Tuned Model — Training vs Validation Loss"
)

plt.xticks(
    sorted(
        set(training_history["epoch"])
        .union(
            set(validation_history["epoch"])
        )
    )
)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# %% Cell 20
# ============================================================
# 18. BERT FINE-TUNED MODEL — CONFUSION MATRIX
# BASELINE ONLY
# ============================================================

cm = confusion_matrix(
    baseline_true_labels,
    baseline_predictions
)

fig, ax = plt.subplots(
    figsize=(6, 5)
)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["0", "1"]
).plot(
    ax=ax,
    values_format="d",
    colorbar=False
)

ax.set_title(
    "BERT Fine-Tuned Model — Confusion Matrix"
)

ax.set_xlabel(
    "Predicted Label"
)

ax.set_ylabel(
    "True Label"
)

plt.tight_layout()
plt.show()

# ----------------------------------------------------------------------------
# ## Important interpretation
# 
# The **baseline row must be compared with the original BERT result**.
# 
# If the original run was:
# 
# - Accuracy: 99.93%
# - Precision: 99.93%
# - Recall: 99.93%
# - F1-Score: 99.93%
# 
# then this notebook is using the same BERT data representation and the same
# BERT hyperparameters rather than the earlier incorrect scaled/one-hot
# reconstruction approach.
# 
# A small numerical difference on a fresh run does not by itself mean the
# pipeline changed; BERT training can vary between runs. The important point is
# that the baseline code here follows the original notebook's BERT process.
