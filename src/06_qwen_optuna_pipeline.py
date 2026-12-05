# Source notebook: QWEN_Optuna_Final_FIXED_70_30_3Trials_2Epochs.ipynb
# Project: From Tabular Data to Text: Comparing Machine Learning, BERT, and Lightweight LLMs for Baldness Prediction
# Generated companion script. Run in a compatible notebook/Colab environment.
# Notebook magics/shell commands are retained as comments; see the .ipynb for execution.


# %% Cell 1
# ================================================================
# FINAL EXPERIMENT CONFIGURATION
# ================================================================
# Main dataset split: 70% training / 30% untouched test
# Optuna split inside the 70% training portion: 80% / 20%
# Optuna trials: exactly 3
# Epochs per trial: exactly 2
N_TRIALS_QWEN = 3
FIXED_EPOCHS = 2
SEED = 42

# ----------------------------------------------------------------------------
# # QWEN2.5-0.5B — Optuna Hyperparameter Tuning (6 Serialization Variants)
# 
# This notebook trains QWEN2.5-0.5B with LoRA for binary baldness classification across six serialization strategies.
# 
# ## Experimental protocol
# - **70% training / 30% held-out test**, stratified with `random_state=42`.
# - Missing values are handled **after the split**, using statistics learned from the training set only.
# - Categorical missing values are represented as `Unknown`.
# - Numeric missing values use the training-set median.
# - The 30% test set is never used for Optuna tuning.
# - Optuna splits the 70% training portion into **80% optimization-train / 20% validation**.
# - The best hyperparameters are then retrained on the full 70% training set.
# - Final metrics are reported once on the untouched 30% test set.
# - QWEN uses standard FP32 + LoRA; `torchao` is not required.


# %% Cell 3
# ================================================================
# 1. INSTALL REQUIRED LIBRARIES
# ================================================================
# This notebook uses standard FP32 QWEN + LoRA; torchao is NOT required.
# Removing an old/incompatible torchao installation prevents PEFT from
# dispatching through torchao and fixes the torchao 0.10 vs >0.16 error.
# ================================================================

# NOTEBOOK COMMAND: !pip -q uninstall -y torchao
# NOTEBOOK COMMAND: !pip -q install -U transformers peft accelerate optuna openpyxl


# %% Cell 4
# ================================================================
# 2. IMPORTS + REPRODUCIBILITY
# ================================================================

import os
import gc
import random
import warnings

import numpy as np
import pandas as pd
import torch
import optuna

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from IPython.display import display

warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print("=" * 100)
print("GPU CONFIGURATION")
print("=" * 100)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"Memory: {mem_gb:.2f} GB")
else:
    print("WARNING: No GPU detected — QWEN LoRA tuning will be very slow on CPU.")

print("\nPackage setup:")
try:
    import torchao
    print("WARNING: torchao is installed. It is not needed by this notebook.")
except ImportError:
    print("torchao: not installed (expected; standard FP32 LoRA is used).")


# %% Cell 5
# ================================================================
# 3. LOAD DATA + MISSING-VALUE HANDLING + 70/30 TRAIN/TEST SPLIT
# ================================================================
# IMPORTANT:
#   1. Remove rows with a missing TARGET before splitting.
#   2. Split first (70% train / 30% held-out test).
#   3. Learn imputation values ONLY from the 70% training set.
#   4. Apply those learned values to the 30% test set.
#   5. Do NOT one-hot encode features for QWEN; the LLM receives serialized text.
# ================================================================

DATA_PATH = "/kaggle/input/datasets/mridhafahadhossain/baldness-dataset-csv1/baldness_dataset.csv"

df = pd.read_csv(DATA_PATH)
df = df.drop(columns=["Id"], errors="ignore")

TARGET = "Baldness"

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' was not found.")

print("Original dataset shape:", df.shape)
print("Total missing values before preprocessing:", int(df.isna().sum().sum()))

# A missing target cannot be used for supervised learning, so remove it.
target_missing = int(df[TARGET].isna().sum())
if target_missing > 0:
    print(f"Removing {target_missing} rows with missing target '{TARGET}'.")
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)

X = df.drop(columns=[TARGET]).copy()
y = df[TARGET].copy()

# Ensure binary target labels are numeric 0/1 when necessary.
if not pd.api.types.is_numeric_dtype(y):
    unique_labels = list(pd.Series(y).dropna().unique())
    if len(unique_labels) != 2:
        raise ValueError(f"Expected a binary target, but found labels: {unique_labels}")
    label_map = {unique_labels[0]: 0, unique_labels[1]: 1}
    print("Target label mapping:", label_map)
    y = y.map(label_map)

y = y.astype(int)

# -------------------- 70/30 split --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=SEED,
    stratify=y
)

X_train = X_train.copy()
X_test = X_test.copy()
y_train = y_train.copy()
y_test = y_test.copy()

numeric_features = [
    col for col in X_train.columns
    if pd.api.types.is_numeric_dtype(X_train[col])
]

categorical_features = [
    col for col in X_train.columns
    if col not in numeric_features
]

print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)

# -------------------- Missing-value handling --------------------
# Numeric: median learned from TRAIN ONLY.
for col in numeric_features:
    train_median = X_train[col].median()
    if pd.isna(train_median):
        raise ValueError(f"Column '{col}' is entirely missing in the training set.")
    X_train[col] = X_train[col].fillna(train_median)
    X_test[col] = X_test[col].fillna(train_median)

# Categorical: explicit 'Unknown' preserves the fact that the value was missing.
for col in categorical_features:
    X_train[col] = X_train[col].fillna("Unknown").astype(str)
    X_test[col] = X_test[col].fillna("Unknown").astype(str)

print("\nMissing-value handling completed.")
print("Remaining missing values in X_train:", int(X_train.isna().sum().sum()))
print("Remaining missing values in X_test :", int(X_test.isna().sum().sum()))

if X_train.isna().sum().sum() or X_test.isna().sum().sum():
    raise ValueError("Missing values remain after preprocessing.")

FEATURES = list(X_train.columns)
train_labels = np.asarray(y_train).astype(int)
test_labels = np.asarray(y_test).astype(int)

print("\nX_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

print("\nTraining distribution:")
print(pd.Series(train_labels).value_counts().sort_index())

print("\nTesting distribution:")
print(pd.Series(test_labels).value_counts().sort_index())

display(X_train.head())


# %% Cell 6
# ================================================================
# 4. SERIALIZATION FUNCTIONS (same 6 strategies used for the QWEN baseline)
# ================================================================

def clean_value(value):
    if pd.isna(value):
        return "Unknown"
    return str(value)


# ---- 1. Baseline ----
def serialize_baseline(row):
    parts = [f"{feature}: {clean_value(row[feature])}" for feature in FEATURES]
    return "; ".join(parts)


# ---- 2. Human-Readable ----
def serialize_human(row):
    parts = [f"The patient's {feature} is {clean_value(row[feature])}" for feature in FEATURES]
    return ". ".join(parts) + "."


# ---- Feature knowledge descriptions ----
KNOWLEDGE = {
    "Genetics": "represents hereditary influence related to baldness",
    "Hormonal Changes": "represents hormonal factors that may affect hair loss",
    "Medical Conditions": "represents health conditions that may affect hair loss",
    "Medications & Treatments": "represents treatments or medicines that may influence hair condition",
    "Nutritional Deficiencies": "represents lack of nutrients that may affect hair health",
    "Stress": "represents psychological or physical stress that may contribute to hair loss",
    "Age": "represents the age of the person and may be associated with baldness",
    "Poor Hair Care Habits": "represents hair-care behaviors that may affect hair health",
    "Environmental Factors": "represents environmental conditions that may affect hair health",
    "Smoking": "represents smoking behavior that may negatively affect hair health",
    "Weight Loss": "represents weight reduction that may be associated with physiological or nutritional changes",
}


# ---- 3. Feature Knowledge Augmentation ----
def serialize_knowledge(row):
    parts = []
    for feature in FEATURES:
        value = clean_value(row[feature])
        explanation = KNOWLEDGE.get(feature, "represents a factor related to hair health")
        parts.append(f"{feature} {explanation}. The observed value is {value}.")
    return " ".join(parts)


# ---- 4. Human-Readable + Knowledge ----
def serialize_human_knowledge(row):
    return serialize_human(row) + " " + serialize_knowledge(row)


# ---- 5. Numeric Feature Knowledge ----
def serialize_numeric_knowledge(row):
    parts = []
    for feature in FEATURES:
        value = clean_value(row[feature])
        if feature.lower() == "age":
            parts.append(f"Age is a numerical demographic feature. The observed age value is {value}.")
        else:
            explanation = KNOWLEDGE.get(feature, "represents a factor related to hair health")
            parts.append(f"{feature} {explanation}. The observed value is {value}.")
    return " ".join(parts)


# ---- 6. Standard Terse ----
def serialize_terse(row):
    parts = [f"{feature}={clean_value(row[feature])}" for feature in FEATURES]
    return " | ".join(parts)


# ---- PyTorch Dataset ----
class TextClassificationDataset(Dataset):

    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoding = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[index], dtype=torch.long)
        }


def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


print("Serialization functions ready:")
print(" 1. serialize_baseline")
print(" 2. serialize_human")
print(" 3. serialize_knowledge")
print(" 4. serialize_human_knowledge")
print(" 5. serialize_numeric_knowledge")
print(" 6. serialize_terse")


# %% Cell 7
# ================================================================
# 5. QWEN — COMMON OPTUNA SETUP
# ================================================================
# Search space is IDENTICAL to the TinyLlama Optuna experiments, so QWEN and
# TinyLlama results are tuned under the same conditions and can be compared
# fairly (rather than QWEN using one fixed manual config).
# ================================================================

QWEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

N_TRIALS_QWEN = 3         # 10 trials gives a meaningful initial search; increase to 20+ if GPU budget allows
MAX_LENGTH_QWEN = 256
TRAIN_BATCH_SIZE_QWEN = 2
TEST_BATCH_SIZE_QWEN = 4
GRADIENT_ACCUMULATION_QWEN = 2

print("QWEN Optuna trials per model:", N_TRIALS_QWEN)
print("Epoch range: 1-5 (tuned)")
print("Max length:", MAX_LENGTH_QWEN)
print("Batch size:", TRAIN_BATCH_SIZE_QWEN)
print("Gradient accumulation:", GRADIENT_ACCUMULATION_QWEN)
print("Precision: FP32")


# ----------------------------------------------------------------
# OPTUNA SEARCH SPACE (same as TinyLlama)
# ----------------------------------------------------------------

def suggest_qwen_parameters(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True),
        "lora_r": trial.suggest_categorical("lora_r", [4, 8, 16]),
        "lora_alpha": trial.suggest_categorical("lora_alpha", [8, 16, 32, 64]),
        "lora_dropout": trial.suggest_float("lora_dropout", 0.0, 0.20),
        "epochs": FIXED_EPOCHS,
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.01),
    }


# ----------------------------------------------------------------
# BUILD A FRESH QWEN + LoRA MODEL FOR GIVEN HYPERPARAMETERS
# ----------------------------------------------------------------

def create_qwen_model(params, tokenizer):
    model = AutoModelForSequenceClassification.from_pretrained(
        QWEN_MODEL,
        num_labels=2,
        torch_dtype=torch.float32
    )

    model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=params["lora_r"],
        lora_alpha=params["lora_alpha"],
        lora_dropout=params["lora_dropout"],
        target_modules=["q_proj", "v_proj"],
        modules_to_save=["score"],
        bias="none"
    )

    model = get_peft_model(model, lora_config)
    model.to(device)

    return model


# ----------------------------------------------------------------
# GET A TOKENIZER (pad token fallback to eos, same as baseline QWEN code)
# ----------------------------------------------------------------

def get_qwen_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


# ----------------------------------------------------------------
# TRAIN A MODEL FOR N EPOCHS ON GIVEN TEXTS/LABELS
# (shared by both the Optuna trial function and the final full retrain)
# ----------------------------------------------------------------

def train_qwen_model(model, tokenizer, texts, labels, epochs, learning_rate, weight_decay):

    dataset = TextClassificationDataset(texts, labels, tokenizer, MAX_LENGTH_QWEN)

    loader = DataLoader(
        dataset,
        batch_size=TRAIN_BATCH_SIZE_QWEN,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    model.train()

    for epoch in range(epochs):
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for batch_number, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            batch_labels = batch["labels"].to(device, non_blocking=True)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=batch_labels
            )

            loss = outputs.loss
            (loss / GRADIENT_ACCUMULATION_QWEN).backward()

            if (batch_number + 1) % GRADIENT_ACCUMULATION_QWEN == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item()

        if len(loader) % GRADIENT_ACCUMULATION_QWEN != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        average_loss = total_loss / len(loader)
        print(f"Epoch {epoch + 1}/{epochs} | Loss: {average_loss:.4f}")

    del optimizer
    return model


# ----------------------------------------------------------------
# EVALUATE A MODEL -> accuracy, precision, recall, f1
# ----------------------------------------------------------------

def evaluate_qwen_model(model, tokenizer, texts, labels, batch_size=TEST_BATCH_SIZE_QWEN):

    dataset = TextClassificationDataset(texts, labels, tokenizer, MAX_LENGTH_QWEN)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model.eval()
    predictions, true_labels = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)

            predictions.extend(preds.cpu().numpy().tolist())
            true_labels.extend(batch["labels"].numpy().tolist())

    accuracy = accuracy_score(true_labels, predictions)
    precision = precision_score(true_labels, predictions, zero_division=0)
    recall = recall_score(true_labels, predictions, zero_division=0)
    f1 = f1_score(true_labels, predictions, zero_division=0)

    return accuracy, precision, recall, f1


# ----------------------------------------------------------------
# OPTUNA OBJECTIVE: split the 70% training portion into 80% Optuna-train / 20% validation
# ----------------------------------------------------------------

def train_qwen_trial(trial, opt_train_texts, validation_texts, opt_train_labels, validation_labels, n_trials):

    params = suggest_qwen_parameters(trial)

    print("\n" + "-" * 90)
    print(f"OPTUNA TRIAL {trial.number + 1}/{n_trials}")
    print("-" * 90)
    for key, value in params.items():
        print(f"{key}: {value}")

    tokenizer = get_qwen_tokenizer()

    model = create_qwen_model(params, tokenizer)

    model = train_qwen_model(
        model, tokenizer,
        opt_train_texts, opt_train_labels,
        epochs=params["epochs"],
        learning_rate=params["learning_rate"],
        weight_decay=params["weight_decay"]
    )

    accuracy, precision, recall, f1 = evaluate_qwen_model(
        model, tokenizer, validation_texts, validation_labels
    )

    print(f"\nValidation F1: {f1 * 100:.2f}%")

    trial.set_user_attr("accuracy", accuracy)
    trial.set_user_attr("precision", precision)
    trial.set_user_attr("recall", recall)
    trial.set_user_attr("f1", f1)

    del model, tokenizer
    cleanup_memory()

    return f1


# ----------------------------------------------------------------
# FULL PIPELINE FOR ONE SERIALIZATION VARIANT:
#   1. Serialize train/test text
#   2. 80/20 train/validation split inside the 70% training portion (for Optuna)
#   3. Run Optuna study (N_TRIALS_QWEN trials)
#   4. Retrain with the BEST hyperparameters on the FULL training set
#   5. Evaluate the retrained model on the held-out TEST set
#   6. Return + save results
# ----------------------------------------------------------------

def run_qwen_hpo(model_name, serializer, study_name, save_dir="."):

    print("\n\n")
    print("=" * 120)
    print(model_name)
    print("=" * 120)

    # ---- 1. Serialize ----
    print("\nCreating serialization...")
    all_train_texts = [serializer(row) for _, row in X_train.iterrows()]
    test_texts = [serializer(row) for _, row in X_test.iterrows()]

    print("Example serialized record:")
    print("-" * 100)
    print(all_train_texts[0][:800])
    print("-" * 100)

    # ---- 2. Train / validation split (only for the Optuna search) ----
    opt_train_texts, validation_texts, opt_train_labels, validation_labels = train_test_split(
        all_train_texts, train_labels,
        test_size=0.20, random_state=SEED, stratify=train_labels
    )

    print("Optuna-train samples:", len(opt_train_texts))
    print("Validation samples  :", len(validation_texts))
    print("Held-out test samples:", len(test_texts))

    # ---- 3. Optuna study ----
    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        sampler=optuna.samplers.TPESampler(seed=SEED)
    )

    print(f"\nStarting {N_TRIALS_QWEN} Optuna trials...")

    study.optimize(
        lambda trial: train_qwen_trial(
            trial, opt_train_texts, validation_texts,
            opt_train_labels, validation_labels, N_TRIALS_QWEN
        ),
        n_trials=N_TRIALS_QWEN,
        gc_after_trial=True
    )

    best_trial = study.best_trial

    print("\n" + "=" * 100)
    print("BEST OPTUNA TRIAL")
    print("=" * 100)
    print("Best Trial:", best_trial.number + 1)
    print(f"Validation F1: {best_trial.value * 100:.2f}%")
    print("\nBest Hyperparameters:")
    for key, value in best_trial.params.items():
        print(f"{key}: {value}")

    # ---- 4. Retrain on FULL training set with best hyperparameters ----
    print("\n" + "=" * 100)
    print("RETRAINING ON FULL TRAINING SET WITH BEST HYPERPARAMETERS")
    print("=" * 100)

    best_params = best_trial.params
    final_tokenizer = get_qwen_tokenizer()
    final_model = create_qwen_model(best_params, final_tokenizer)

    final_model = train_qwen_model(
        final_model, final_tokenizer,
        all_train_texts, train_labels,
        epochs=FIXED_EPOCHS,
        learning_rate=best_params["learning_rate"],
        weight_decay=best_params["weight_decay"]
    )

    # ---- 5. Evaluate on the held-out TEST set ----
    print("\nEvaluating on held-out test set...")
    accuracy, precision, recall, f1 = evaluate_qwen_model(
        final_model, final_tokenizer, test_texts, test_labels
    )

    print("\n" + "-" * 60)
    print(f"TEST Accuracy : {accuracy * 100:.2f}%")
    print(f"TEST Precision: {precision * 100:.2f}%")
    print(f"TEST Recall   : {recall * 100:.2f}%")
    print(f"TEST F1 Score : {f1 * 100:.2f}%")
    print("-" * 60)

    # ---- 6. Result tables ----
    result_df = pd.DataFrame({
        "Model Name": [model_name],
        "Accuracy": [f"{accuracy * 100:.2f}%"],
        "Precision": [f"{precision * 100:.2f}%"],
        "Recall": [f"{recall * 100:.2f}%"],
        "F1 Score": [f"{f1 * 100:.2f}%"]
    })

    print("\nFINAL RESULT (held-out test set):")
    display(result_df)

    params_df = pd.DataFrame({
        "Model Name": [model_name],
        "Base LLM": [QWEN_MODEL],
        "Optuna Trials": [N_TRIALS_QWEN],
        "Best Trial": [best_trial.number + 1],
        "Learning Rate": [best_params["learning_rate"]],
        "LoRA r": [best_params["lora_r"]],
        "LoRA Alpha": [best_params["lora_alpha"]],
        "LoRA Dropout": [best_params["lora_dropout"]],
        "Epochs": [FIXED_EPOCHS],
        "Weight Decay": [best_params["weight_decay"]],
        "Val F1": [best_trial.value],
        "Test Accuracy": [accuracy],
        "Test Precision": [precision],
        "Test Recall": [recall],
        "Test F1": [f1]
    })

    safe_name = model_name.replace(" ", "_").replace("+", "and")
    result_path = os.path.join(save_dir, f"{safe_name}_Result.xlsx")
    params_path = os.path.join(save_dir, f"{safe_name}_Best_Parameters.xlsx")

    result_df.to_excel(result_path, index=False)
    params_df.to_excel(params_path, index=False)

    print(f"\nSaved: {result_path}")
    print(f"Saved: {params_path}")

    # ---- Cleanup ----
    del final_model, final_tokenizer
    del all_train_texts, test_texts, opt_train_texts, validation_texts
    del study
    cleanup_memory()

    return result_df, params_df


print("\n" + "=" * 100)
print("QWEN COMMON OPTUNA SETUP COMPLETED")
print("=" * 100)
print("\nRun each of the next 6 cells to tune one QWEN serialization variant at a time.")


# %% Cell 8
# ================================================================
# 5A. ENVIRONMENT CHECK
# ================================================================
# torchao is intentionally not used. If you ran an older version of this
# notebook in the same runtime, restart the runtime once after Cell 1.
# Then run this check before starting Section 6.
# ================================================================

try:
    import torchao
    print("WARNING: torchao is still installed. Restart the runtime after Cell 1.")
except ImportError:
    print("Environment OK: torchao is not installed.")

# ----------------------------------------------------------------------------
# ## 6.1 QWEN Baseline


# %% Cell 10
# ================================================================
# 6.1 QWEN BASELINE
# OPTUNA = {N_TRIALS_QWEN} TRIALS (see setup cell)
# ================================================================

result_qwen_baseline_optuna, params_qwen_baseline_optuna = run_qwen_hpo(
    model_name="QWEN Baseline (Tuned)",
    serializer=serialize_baseline,
    study_name="QWEN_Baseline_Optuna"
)

# ----------------------------------------------------------------------------
# ## 6.2 QWEN + Human-Readable Serialization


# %% Cell 12
# ================================================================
# 6.2 QWEN + HUMAN-READABLE SERIALIZATION
# OPTUNA = {N_TRIALS_QWEN} TRIALS (see setup cell)
# ================================================================

result_qwen_human_readable_optuna, params_qwen_human_readable_optuna = run_qwen_hpo(
    model_name="QWEN Human-Readable Serialization (Tuned)",
    serializer=serialize_human,
    study_name="QWEN_Human_Readable_Optuna"
)

# ----------------------------------------------------------------------------
# ## 6.3 QWEN + Feature Knowledge Augmentation


# %% Cell 14
# ================================================================
# 6.3 QWEN + FEATURE KNOWLEDGE AUGMENTATION
# OPTUNA = {N_TRIALS_QWEN} TRIALS (see setup cell)
# ================================================================

result_qwen_feature_knowledge_optuna, params_qwen_feature_knowledge_optuna = run_qwen_hpo(
    model_name="QWEN Feature Knowledge Augmentation (Tuned)",
    serializer=serialize_knowledge,
    study_name="QWEN_Feature_Knowledge_Optuna"
)

# ----------------------------------------------------------------------------
# ## 6.4 QWEN + Human-Readable + Knowledge


# %% Cell 16
# ================================================================
# 6.4 QWEN + HUMAN-READABLE + KNOWLEDGE
# OPTUNA = {N_TRIALS_QWEN} TRIALS (see setup cell)
# ================================================================

result_qwen_human_knowledge_optuna, params_qwen_human_knowledge_optuna = run_qwen_hpo(
    model_name="QWEN Human-Readable + Knowledge (Tuned)",
    serializer=serialize_human_knowledge,
    study_name="QWEN_Human_Knowledge_Optuna"
)

# ----------------------------------------------------------------------------
# ## 6.5 QWEN + Numeric Feature Knowledge


# %% Cell 18
# ================================================================
# 6.5 QWEN + NUMERIC FEATURE KNOWLEDGE
# OPTUNA = {N_TRIALS_QWEN} TRIALS (see setup cell)
# ================================================================

result_qwen_numeric_knowledge_optuna, params_qwen_numeric_knowledge_optuna = run_qwen_hpo(
    model_name="QWEN Numeric Feature Knowledge (Tuned)",
    serializer=serialize_numeric_knowledge,
    study_name="QWEN_Numeric_Knowledge_Optuna"
)

# ----------------------------------------------------------------------------
# ## 6.6 QWEN + Standard Terse Serialization


# %% Cell 20
# ================================================================
# 6.6 QWEN + STANDARD TERSE SERIALIZATION
# OPTUNA = {N_TRIALS_QWEN} TRIALS (see setup cell)
# ================================================================

result_qwen_terse_optuna, params_qwen_terse_optuna = run_qwen_hpo(
    model_name="QWEN Standard Terse Serialization (Tuned)",
    serializer=serialize_terse,
    study_name="QWEN_Terse_Optuna"
)

# ----------------------------------------------------------------------------
# ## 7. Final Comparison — All 6 Tuned QWEN Variants


# %% Cell 22
# ================================================================
# COMBINE ALL 6 TUNED QWEN RESULTS INTO ONE TABLE
# ================================================================

all_qwen_results_df = pd.concat(
    [result_qwen_baseline_optuna, result_qwen_human_readable_optuna, result_qwen_feature_knowledge_optuna, result_qwen_human_knowledge_optuna, result_qwen_numeric_knowledge_optuna, result_qwen_terse_optuna],
    ignore_index=True
)

print("=" * 110)
print("FINAL RESULTS — ALL 6 OPTUNA-TUNED QWEN VARIANTS (held-out test set)")
print("=" * 110)

display(all_qwen_results_df)

all_qwen_results_df.to_excel("QWEN_All_Tuned_Results.xlsx", index=False)
print("\nSaved: QWEN_All_Tuned_Results.xlsx")
