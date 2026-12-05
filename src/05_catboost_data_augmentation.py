# Source notebook: CatBoost_Data_Augmentation_Final.ipynb
# Project: From Tabular Data to Text: Comparing Machine Learning, BERT, and Lightweight LLMs for Baldness Prediction
# Generated companion script. Run in a compatible notebook/Colab environment.
# Notebook magics/shell commands are retained as comments; see the .ipynb for execution.

# ----------------------------------------------------------------------------
# # CatBoost Data Augmentation — Final Experiment
# 
# This notebook is specifically for the **CatBoost base model** with the four requested augmentation techniques:
# 
# 1. None (Baseline)
# 2. Random Oversampling
# 3. SMOTE
# 4. ADASYN
# 
# The preprocessing follows the uploaded original notebook:
# 
# - Target: `Baldness`
# - `Id` is removed if present
# - Numerical feature: `Age`
# - All other predictors: categorical
# - Numerical missing values: median
# - Categorical missing values: most frequent (mode)
# - Categorical features: One-Hot Encoding
# - Numerical features: StandardScaler
# - Train/test split: 70/30 stratified
# - Random state: 42
# 
# ### Leakage prevention
# The split is performed **before** fitting the imputer, scaler, and encoder. The preprocessing is fitted only on the training data.
# 
# ### Augmentation rule
# Augmentation is applied **only to the training data**. The test set is never augmented or resampled.
# 
# ### Final result table
# The final table contains **only**:
# 
# - Work Name
# - Accuracy
# - Precision
# - Recall
# - F1-Score
# 
# No AUC or other metrics are included in the final result table.


# %% Cell 2
# ============================================================
# 1. INSTALL / IMPORT LIBRARIES
# ============================================================

# NOTEBOOK COMMAND: !pip -q install catboost imbalanced-learn openpyxl

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from IPython.display import display

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from imblearn.over_sampling import RandomOverSampler, SMOTE, ADASYN
from catboost import CatBoostClassifier

RANDOM_STATE = 42
TEST_SIZE = 0.30

print("Libraries imported successfully.")


# %% Cell 3
# ============================================================
# 2. LOAD DATASET
# ============================================================

DATA_PATH = "baldness_dataset.csv"

# If the dataset is not already in the Colab working directory,
# upload it manually.
if not os.path.exists(DATA_PATH):
    from google.colab import files
    print(f"{DATA_PATH} was not found. Please upload the dataset.")
    uploaded = files.upload()

    if DATA_PATH not in uploaded:
        # Use the first uploaded CSV if its name is different
        csv_files = [name for name in uploaded if name.lower().endswith(".csv")]
        if len(csv_files) == 0:
            raise FileNotFoundError(
                "No CSV file was uploaded."
            )
        DATA_PATH = csv_files[0]

df = pd.read_csv(DATA_PATH)

print("Dataset:", DATA_PATH)
print("Shape:", df.shape)

display(df.head())


# %% Cell 4
# ============================================================
# 3. BASIC DATA CHECK
# ============================================================

print("Columns:")
print(df.columns.tolist())

print("\nMissing values:")
display(df.isnull().sum().to_frame("Missing Values"))

print("\nTarget distribution:")
display(
    df["Baldness"]
      .value_counts()
      .sort_index()
      .to_frame("Count")
)


# %% Cell 5
# ============================================================
# 4. DEFINE FEATURES AND TARGET
# ============================================================

TARGET = "Baldness"

if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' was not found."
    )

# Match the original notebook: remove Id if present.
if "Id" in df.columns:
    df = df.drop(columns=["Id"])

X = df.drop(columns=[TARGET]).copy()
y = df[TARGET].copy()

# Match the original notebook:
# Age = numerical
# All remaining predictors = categorical
if "Age" not in X.columns:
    raise ValueError(
        "The feature 'Age' was not found."
    )

numeric_features = ["Age"]
categorical_features = [
    col for col in X.columns
    if col != "Age"
]

print("Numerical features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)

print("\nTotal predictors:", X.shape[1])


# %% Cell 6
# ============================================================
# 5. TRAIN / TEST SPLIT
# ============================================================
# IMPORTANT:
# Split BEFORE fitting preprocessing.
# This prevents information from the test set entering
# the imputer, scaler, or encoder.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

print("\nTraining class distribution:")
display(
    y_train.value_counts()
         .sort_index()
         .to_frame("Count")
)

print("\nTesting class distribution:")
display(
    y_test.value_counts()
        .sort_index()
        .to_frame("Count")
)


# %% Cell 7
# ============================================================
# 6. PREPROCESSING
# ============================================================
# Numerical:
#     median imputation -> StandardScaler
#
# Categorical:
#     most-frequent imputation -> OneHotEncoder
#
# The preprocessor is fitted ONLY on X_train.

try:
    onehot_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True
    )
except TypeError:
    # Compatibility with older scikit-learn versions
    onehot_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse=True
    )

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                (
                    "scaler",
                    StandardScaler()
                )
            ]),
            numeric_features
        ),
        (
            "cat",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "onehot",
                    onehot_encoder
                )
            ]),
            categorical_features
        )
    ]
)

# Fit only on TRAIN
X_train_prepared = preprocessor.fit_transform(X_train)

# Transform TEST using the already-fitted preprocessing
X_test_prepared = preprocessor.transform(X_test)

# CatBoost is given dense numeric arrays.
if hasattr(X_train_prepared, "toarray"):
    X_train_prepared = X_train_prepared.toarray()

if hasattr(X_test_prepared, "toarray"):
    X_test_prepared = X_test_prepared.toarray()

X_train_prepared = np.asarray(
    X_train_prepared,
    dtype=np.float32
)

X_test_prepared = np.asarray(
    X_test_prepared,
    dtype=np.float32
)

print("Prepared X_train:", X_train_prepared.shape)
print("Prepared X_test :", X_test_prepared.shape)

print("NaN in X_train:", np.isnan(X_train_prepared).any())
print("NaN in X_test :", np.isnan(X_test_prepared).any())


# %% Cell 8
# ============================================================
# 7. VERIFY THE ORIGINAL TRAINING DATA
# ============================================================

print("Original training samples:", len(y_train))

original_distribution = (
    pd.Series(y_train)
      .value_counts()
      .sort_index()
)

display(
    original_distribution.to_frame("Count")
)


# %% Cell 9
# ============================================================
# 8. DEFINE AUGMENTATION METHODS
# ============================================================
# All augmentation is performed ONLY on prepared TRAINING data.
#
# None:
#     No resampling.
#
# Random Oversampling:
#     Duplicates minority-class observations.
#
# SMOTE:
#     Generates synthetic minority observations.
#
# ADASYN:
#     Generates synthetic minority observations with emphasis
#     on harder-to-learn regions.
#
# NOTE:
# Because the original preprocessing uses one-hot encoding,
# SMOTE/ADASYN operate in the encoded numerical feature space.
# This is intentionally kept consistent with the requested
# preprocessing pipeline.
# ============================================================

def augment_training_data(method_name):

    if method_name == "None (Baseline)":
        X_aug = X_train_prepared.copy()
        y_aug = np.asarray(y_train).copy()
        return X_aug, y_aug

    if method_name == "Random Oversampling":
        sampler = RandomOverSampler(
            sampling_strategy="auto",
            random_state=RANDOM_STATE
        )

    elif method_name == "SMOTE":
        class_counts = pd.Series(y_train).value_counts()
        min_class_count = int(class_counts.min())

        if min_class_count < 2:
            raise ValueError(
                "SMOTE requires at least 2 samples in each class."
            )

        k_neighbors = min(5, min_class_count - 1)

        sampler = SMOTE(
            sampling_strategy="auto",
            random_state=RANDOM_STATE,
            k_neighbors=k_neighbors
        )

    elif method_name == "ADASYN":
        class_counts = pd.Series(y_train).value_counts()
        min_class_count = int(class_counts.min())

        if min_class_count < 2:
            raise ValueError(
                "ADASYN requires at least 2 samples in each class."
            )

        n_neighbors = min(5, min_class_count - 1)

        sampler = ADASYN(
            sampling_strategy="auto",
            random_state=RANDOM_STATE,
            n_neighbors=n_neighbors
        )

    else:
        raise ValueError(
            f"Unknown augmentation method: {method_name}"
        )

    X_aug, y_aug = sampler.fit_resample(
        X_train_prepared,
        y_train
    )

    return X_aug, np.asarray(y_aug)


augmentation_methods = [
    "None (Baseline)",
    "Random Oversampling",
    "SMOTE",
    "ADASYN"
]

print("Methods to be evaluated:")
for method in augmentation_methods:
    print(" -", method)


# %% Cell 10
# ============================================================
# 9. CATBOOST BASE MODEL
# ============================================================
# This matches the original default CatBoost model:
#
#     CatBoostClassifier(verbose=0)
#
# The SAME CatBoost configuration is used for all four
# augmentation experiments.
#
# Do not change the model parameters between augmentation
# methods because the purpose is to measure the effect of
# augmentation itself.
# ============================================================

def create_catboost_model():
    return CatBoostClassifier(
        verbose=0
    )

print("CatBoost base model:")
print("CatBoostClassifier(verbose=0)")


# %% Cell 11
# ============================================================
# 10. TRAIN AND EVALUATE ONE EXPERIMENT
# ============================================================

def train_and_evaluate(method_name):

    # --------------------------------------------------------
    # Augment TRAINING data only
    # --------------------------------------------------------
    X_aug, y_aug = augment_training_data(
        method_name
    )

    # --------------------------------------------------------
    # Verify augmentation
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print(method_name)
    print("=" * 70)

    print("Original training samples:", len(y_train))
    print("Training samples used:", len(y_aug))

    print("\nClass distribution used for training:")

    distribution = (
        pd.Series(y_aug)
          .value_counts()
          .sort_index()
    )

    display(
        distribution.to_frame("Count")
    )

    # --------------------------------------------------------
    # Train the SAME CatBoost base model
    # --------------------------------------------------------
    model = create_catboost_model()

    model.fit(
        X_aug,
        y_aug
    )

    # --------------------------------------------------------
    # Evaluate on the SAME untouched test set
    # --------------------------------------------------------
    y_pred = model.predict(
        X_test_prepared
    ).ravel()

    # --------------------------------------------------------
    # Calculate exactly the requested metrics
    # --------------------------------------------------------
    accuracy = accuracy_score(
        y_test,
        y_pred
    ) * 100

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    ) * 100

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    ) * 100

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    ) * 100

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

    # Only these five fields are returned.
    return {
        "Work Name": method_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    }


# %% Cell 12
# ============================================================
# 11. RUN ALL FOUR CATBOOST AUGMENTATION EXPERIMENTS
# ============================================================

results = []

for method in augmentation_methods:

    try:
        result = train_and_evaluate(method)
        results.append(result)

    except Exception as error:
        print("\nERROR:", method)
        print(error)
        raise

results_df = pd.DataFrame(results)

print("\nAll four experiments completed successfully.")


# %% Cell 13
# ============================================================
# 12. FINAL RESULT TABLE
# ============================================================
# The final table contains ONLY:
#
# Work Name
# Accuracy
# Precision
# Recall
# F1-Score
# ============================================================

final_results = results_df[
    [
        "Work Name",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score"
    ]
].copy()

# Display all metrics consistently as percentages
for column in [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
]:
    final_results[column] = final_results[column].map(
        lambda value: f"{value:.2f}%"
    )

display(final_results)


# %% Cell 14
# ============================================================
# 13. SAVE FINAL RESULT
# ============================================================

final_results.to_excel(
    "CatBoost_Data_Augmentation_Final_Results.xlsx",
    index=False
)

final_results.to_csv(
    "CatBoost_Data_Augmentation_Final_Results.csv",
    index=False
)

print("Saved:")
print("CatBoost_Data_Augmentation_Final_Results.xlsx")
print("CatBoost_Data_Augmentation_Final_Results.csv")

# ----------------------------------------------------------------------------
# ## Interpretation
# 
# The four rows represent the same CatBoost base model under four different training-data conditions:
# 
# - **None (Baseline):** original training data
# - **Random Oversampling:** minority class duplicated until class balance
# - **SMOTE:** synthetic minority samples generated
# - **ADASYN:** adaptive synthetic minority samples generated
# 
# All four models are evaluated on the **same untouched test set**.
# 
# Therefore, any difference in Accuracy, Precision, Recall, or F1-Score is attributable to the different training-data augmentation conditions, subject to normal model randomness.
# 
# ### Important
# The final comparison table intentionally contains no AUC column, as requested.
