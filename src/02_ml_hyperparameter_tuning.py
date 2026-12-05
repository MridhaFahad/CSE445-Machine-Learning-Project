# Source notebook: 445_5_BEST_LEAKAGE_SAFE_HYPERPARAMETER_TUNING.ipynb
# Project: From Tabular Data to Text: Comparing Machine Learning, BERT, and Lightweight LLMs for Baldness Prediction
# Generated companion script. Run in a compatible notebook/Colab environment.
# Notebook magics/shell commands are retained as comments; see the .ipynb for execution.


# %% Cell 1
# NOTEBOOK COMMAND: !pip install catboost


# %% Cell 2
# NOTEBOOK COMMAND: %load_ext cuml.accel


# %% Cell 3
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,

)

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from xgboost import XGBClassifier
from catboost import CatBoostClassifier


# %% Cell 4
df = pd.read_csv('baldness_dataset.csv')
df = df.drop(columns=['Id'])
df.head()


# %% Cell 5
# ============================================================
# DATA SPLIT + LEAKAGE-SAFE PREPROCESSING
# ============================================================
# IMPORTANT:
# - No imputation is performed before the train/test split.
# - The preprocessor is placed INSIDE every ML pipeline.
# - Therefore imputation, encoding and scaling are fitted separately
#   inside each cross-validation fold.
# - X_test is never used during hyperparameter tuning.
# ============================================================

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

X = df.drop(columns=["Baldness"])
y = df["Baldness"]

categorical_features = [col for col in X.columns if col != "Age"]
numeric_features = ["Age"]

# Dense output keeps all 17 models compatible, including
# HistGradientBoostingClassifier and GaussianNB.
try:
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:
    # Compatibility with older scikit-learn versions
    onehot = OneHotEncoder(handle_unknown="ignore", sparse=False)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", onehot)
            ]),
            categorical_features
        )
    ],
    remainder="drop"
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("Train shape:", X_train.shape)
print("Test shape :", X_test.shape)
print("Train class distribution:")
print(y_train.value_counts(normalize=True).sort_index())
print("\nTest class distribution:")
print(y_test.value_counts(normalize=True).sort_index())

print("\nMissing values in raw training data:", int(X_train.isna().sum().sum()))
print("Missing values in raw test data    :", int(X_test.isna().sum().sum()))

# DO NOT create X_train_prepared / X_test_prepared here.
# Preprocessing is intentionally deferred to each Pipeline.


# %% Cell 6
X.info()


# %% Cell 7
for col in X.columns:
    print(f"\n{col}:")
    print(X[col].unique())


# %% Cell 8
df.isnull().sum()


# %% Cell 9
# ============================================================
# MISSING-VALUE CHECK
# ============================================================
# Do NOT manually fill missing values here.
# Imputation is handled inside the ML Pipeline so that every
# CV fold learns its own imputation statistics from its training fold.
# ============================================================

print("Missing values in complete dataset:")
display(df.isnull().sum().to_frame("Missing Values"))

print("\nTotal missing values:", int(df.isnull().sum().sum()))

if df.isnull().sum().sum() == 0:
    print("No missing values are present in the dataset.")
else:
    print("Missing values are present and will be handled inside the ML pipelines.")


# %% Cell 10
df.isnull().sum().sum()


# %% Cell 11
print("Any null values:", df.isnull().values.any())
print("Total null values:", df.isnull().sum().sum())
print("\nNull values by column:")
print(df.isnull().sum())


# %% Cell 12
# ============================================================
# BASELINE ML MODELS — LEAKAGE-SAFE
# ============================================================
# All 17 baseline models receive the SAME preprocessing pipeline.
# This means no preprocessing is fitted using the test set.
# ============================================================

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    BaggingClassifier,
    StackingClassifier,
    VotingClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.base import clone

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

RANDOM_STATE = 42

# Use GPU automatically when available.
try:
    import torch
    GPU_AVAILABLE = torch.cuda.is_available()
except Exception:
    GPU_AVAILABLE = False

print("GPU available:", GPU_AVAILABLE)

catboost_kwargs = dict(verbose=0, random_state=RANDOM_STATE)
if GPU_AVAILABLE:
    catboost_kwargs.update(task_type="GPU", devices="0")

xgb_kwargs = dict(
    tree_method="hist",
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=1
)
if GPU_AVAILABLE:
    xgb_kwargs["device"] = "cuda"

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "AdaBoost": AdaBoostClassifier(random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    "SVM": SVC(probability=True, random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(n_jobs=-1),
    "Naive Bayes": GaussianNB(),
    "Bagging Classifier": BaggingClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    "Stacking Classifier": StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ("dt", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1))
        ],
        final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        n_jobs=-1
    ),
    "Voting Classifier": VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ("dt", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1))
        ],
        voting="soft",
        n_jobs=-1
    ),
    "CatBoost": CatBoostClassifier(**catboost_kwargs),
    "XGBoost": XGBClassifier(**xgb_kwargs),
    "LightGBM": LGBMClassifier(verbose=-1, random_state=RANDOM_STATE, n_jobs=-1),
    "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "HistGradientBoosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    "Ridge Classifier": RidgeClassifier(random_state=RANDOM_STATE)
}

def make_ml_pipeline(model):
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", clone(model))
    ])

def get_score_for_auc(fitted_pipeline, X_data):
    """Return a continuous score for AUC when the model supports it."""
    if hasattr(fitted_pipeline, "predict_proba"):
        proba = fitted_pipeline.predict_proba(X_data)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
    if hasattr(fitted_pipeline, "decision_function"):
        return fitted_pipeline.decision_function(X_data)
    return None

results = []

print("=" * 80)
print("TRAINING 17 BASELINE ML MODELS")
print("=" * 80)

for name, model in models.items():
    print(f"Training: {name}")

    pipe = make_ml_pipeline(model)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    score = get_score_for_auc(pipe, X_test)

    row = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred) * 100,
        "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0) * 100,
        "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0) * 100,
        "F1": f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100,
    }

    if score is not None:
        try:
            row["AUC"] = roc_auc_score(y_test, score) * 100
        except Exception:
            row["AUC"] = np.nan
    else:
        row["AUC"] = np.nan

    results.append(row)

results_df = (
    pd.DataFrame(results)
    .sort_values("AUC", ascending=False, na_position="last")
    .reset_index(drop=True)
)

display(results_df)

print("\nBaseline models completed:", len(results_df))


# %% Cell 13
results_df = (
    pd.DataFrame(results)
    .sort_values('AUC', ascending=False)
    .reset_index(drop=True)
)

results_df


# %% Cell 14
results_df.to_excel("results.xlsx", index=False)

from google.colab import files
files.download("results.xlsx")


# %% Cell 15
# NOTEBOOK COMMAND: !pip install scikit-optimize
# NOTEBOOK COMMAND: !pip install hyperopt
# NOTEBOOK COMMAND: !pip install optuna
# NOTEBOOK COMMAND: !pip install lightgbm
# NOTEBOOK COMMAND: !pip install catboost
# NOTEBOOK COMMAND: !pip install xgboost


# %% Cell 16
# ============================================================
# LEAKAGE-SAFE HYPERPARAMETER TUNING
# 17 MODELS × 5 METHODS
#
# Methods:
# 1. RandomizedSearchCV
# 2. GridSearchCV
# 3. Hyperopt
# 4. BayesSearchCV
# 5. Optuna
#
# IMPORTANT:
# - Raw X_train/X_test are used.
# - Preprocessing is INSIDE the Pipeline.
# - Imputation/encoding/scaling therefore happen inside each CV fold.
# - X_test is NEVER used to select hyperparameters.
# - The best method for a model is selected using CV score only.
# - The final test set is used only for final reporting.
# ============================================================

# NOTEBOOK COMMAND: !pip install -q scikit-optimize hyperopt optuna catboost lightgbm xgboost

import warnings
import numpy as np
import pandas as pd

from scipy.stats import loguniform, uniform, randint

from sklearn.base import clone
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from skopt import BayesSearchCV
from skopt.space import Real, Integer, Categorical

import optuna
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK, space_eval

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------
RANDOM_STATE = 42
CV_FOLDS = 5

# These are real optimization budgets, not debugging values.
N_RANDOM = 25
N_BAYES = 25
N_OPTUNA = 25
N_HYPEROPT = 25

SCORING = "accuracy"

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

print("=" * 100)
print("17 MODELS × 5 HYPERPARAMETER OPTIMIZATION METHODS")
print("=" * 100)
print(f"CV folds      : {CV_FOLDS}")
print(f"Random trials : {N_RANDOM}")
print(f"Bayes trials  : {N_BAYES}")
print(f"Optuna trials : {N_OPTUNA}")
print(f"Hyperopt      : {N_HYPEROPT}")
print(f"Scoring       : {SCORING}")
print("=" * 100)

# ------------------------------------------------------------
# GPU SETTINGS
# ------------------------------------------------------------
try:
    import torch
    GPU_AVAILABLE = torch.cuda.is_available()
except Exception:
    GPU_AVAILABLE = False

catboost_kwargs = dict(verbose=0, random_state=RANDOM_STATE)
if GPU_AVAILABLE:
    catboost_kwargs.update(task_type="GPU", devices="0")

xgb_kwargs = dict(
    tree_method="hist",
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=1
)
if GPU_AVAILABLE:
    xgb_kwargs["device"] = "cuda"

print("GPU available:", GPU_AVAILABLE)

# ------------------------------------------------------------
# SEARCH SPACE
#
# Every parameter has:
#   grid   -> discrete values for GridSearchCV
#   random -> scipy distribution/list for RandomizedSearchCV
#   bayes  -> skopt search space
#   hyper  -> Hyperopt distribution
#   optuna -> description used by Optuna
#
# The continuous methods search the SAME declared parameter
# bounds represented by the grid values/ranges.
# ------------------------------------------------------------

tuning_configs = {

"Logistic Regression": {
    "model": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "grid": {
        "model__C": [0.01, 0.1, 1, 10, 100]
    },
    "random": {
        "model__C": loguniform(0.01, 100)
    },
    "bayes": {
        "model__C": Real(0.01, 100, prior="log-uniform")
    },
    "hyper": {
        "model__C": hp.loguniform("model__C", np.log(0.01), np.log(100))
    },
    "optuna": {
        "model__C": ("float_log", 0.01, 100)
    }
},

"Decision Tree": {
    "model": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "grid": {
        "model__max_depth": [3, 5, 10, 20, None],
        "model__min_samples_split": [2, 5, 10]
    },
    "random": {
        "model__max_depth": [3, 5, 10, 20, None],
        "model__min_samples_split": randint(2, 11)
    },
    "bayes": {
        "model__max_depth": Integer(3, 20),
        "model__min_samples_split": Integer(2, 10)
    },
    "hyper": {
        "model__max_depth": hp.choice("model__max_depth", [3, 5, 10, 20, None]),
        "model__min_samples_split": hp.quniform("model__min_samples_split", 2, 10, 1)
    },
    "optuna": {
        "model__max_depth": ("int_or_none", 3, 20),
        "model__min_samples_split": ("int", 2, 10)
    }
},

"Random Forest": {
    "model": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    "grid": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5, 10]
    },
    "random": {
        "model__n_estimators": randint(100, 301),
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": randint(2, 11)
    },
    "bayes": {
        "model__n_estimators": Integer(100, 300),
        "model__max_depth": Integer(5, 20),
        "model__min_samples_split": Integer(2, 10)
    },
    "hyper": {
        "model__n_estimators": hp.quniform("model__n_estimators", 100, 300, 1),
        "model__max_depth": hp.choice("model__max_depth", [None, 10, 20]),
        "model__min_samples_split": hp.quniform("model__min_samples_split", 2, 10, 1)
    },
    "optuna": {
        "model__n_estimators": ("int", 100, 300),
        "model__max_depth": ("int_or_none", 5, 20),
        "model__min_samples_split": ("int", 2, 10)
    }
},

"AdaBoost": {
    "model": AdaBoostClassifier(random_state=RANDOM_STATE),
    "grid": {
        "model__n_estimators": [50, 100, 200],
        "model__learning_rate": [0.01, 0.1, 0.5, 1.0]
    },
    "random": {
        "model__n_estimators": randint(50, 201),
        "model__learning_rate": loguniform(0.01, 1.0)
    },
    "bayes": {
        "model__n_estimators": Integer(50, 200),
        "model__learning_rate": Real(0.01, 1.0, prior="log-uniform")
    },
    "hyper": {
        "model__n_estimators": hp.quniform("model__n_estimators", 50, 200, 1),
        "model__learning_rate": hp.loguniform("model__learning_rate", np.log(0.01), np.log(1.0))
    },
    "optuna": {
        "model__n_estimators": ("int", 50, 200),
        "model__learning_rate": ("float_log", 0.01, 1.0)
    }
},

"Gradient Boosting": {
    "model": GradientBoostingClassifier(random_state=RANDOM_STATE),
    "grid": {
        "model__n_estimators": [50, 100, 200],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "model__max_depth": [2, 3, 5]
    },
    "random": {
        "model__n_estimators": randint(50, 201),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__max_depth": randint(2, 6)
    },
    "bayes": {
        "model__n_estimators": Integer(50, 200),
        "model__learning_rate": Real(0.01, 0.2, prior="log-uniform"),
        "model__max_depth": Integer(2, 5)
    },
    "hyper": {
        "model__n_estimators": hp.quniform("model__n_estimators", 50, 200, 1),
        "model__learning_rate": hp.loguniform("model__learning_rate", np.log(0.01), np.log(0.2)),
        "model__max_depth": hp.quniform("model__max_depth", 2, 5, 1)
    },
    "optuna": {
        "model__n_estimators": ("int", 50, 200),
        "model__learning_rate": ("float_log", 0.01, 0.2),
        "model__max_depth": ("int", 2, 5)
    }
},

"SVM": {
    "model": SVC(probability=True, random_state=RANDOM_STATE),
    "grid": {
        "model__C": [0.01, 0.1, 1, 10, 100],
        "model__kernel": ["linear", "rbf"],
        "model__gamma": ["scale", "auto"]
    },
    "random": {
        "model__C": loguniform(0.01, 100),
        "model__kernel": ["linear", "rbf"],
        "model__gamma": ["scale", "auto"]
    },
    "bayes": {
        "model__C": Real(0.01, 100, prior="log-uniform"),
        "model__kernel": Categorical(["linear", "rbf"]),
        "model__gamma": Categorical(["scale", "auto"])
    },
    "hyper": {
        "model__C": hp.loguniform("model__C", np.log(0.01), np.log(100)),
        "model__kernel": hp.choice("model__kernel", ["linear", "rbf"]),
        "model__gamma": hp.choice("model__gamma", ["scale", "auto"])
    },
    "optuna": {
        "model__C": ("float_log", 0.01, 100),
        "model__kernel": ("categorical", ["linear", "rbf"]),
        "model__gamma": ("categorical", ["scale", "auto"])
    }
},

"KNN": {
    "model": KNeighborsClassifier(n_jobs=-1),
    "grid": {
        "model__n_neighbors": [3, 5, 7, 11, 15],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2]
    },
    "random": {
        "model__n_neighbors": randint(3, 16),
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2]
    },
    "bayes": {
        "model__n_neighbors": Integer(3, 15),
        "model__weights": Categorical(["uniform", "distance"]),
        "model__p": Integer(1, 2)
    },
    "hyper": {
        "model__n_neighbors": hp.quniform("model__n_neighbors", 3, 15, 1),
        "model__weights": hp.choice("model__weights", ["uniform", "distance"]),
        "model__p": hp.choice("model__p", [1, 2])
    },
    "optuna": {
        "model__n_neighbors": ("int", 3, 15),
        "model__weights": ("categorical", ["uniform", "distance"]),
        "model__p": ("int", 1, 2)
    }
},

"Naive Bayes": {
    "model": GaussianNB(),
    "grid": {
        "model__var_smoothing": [1e-11, 1e-10, 1e-9, 1e-8, 1e-7]
    },
    "random": {
        "model__var_smoothing": loguniform(1e-11, 1e-7)
    },
    "bayes": {
        "model__var_smoothing": Real(1e-11, 1e-7, prior="log-uniform")
    },
    "hyper": {
        "model__var_smoothing": hp.loguniform("model__var_smoothing", np.log(1e-11), np.log(1e-7))
    },
    "optuna": {
        "model__var_smoothing": ("float_log", 1e-11, 1e-7)
    }
},

"Bagging Classifier": {
    "model": BaggingClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    "grid": {
        "model__n_estimators": [50, 100, 200],
        "model__max_samples": [0.5, 0.75, 1.0],
        "model__max_features": [0.5, 0.75, 1.0]
    },
    "random": {
        "model__n_estimators": randint(50, 201),
        "model__max_samples": uniform(0.5, 0.5),
        "model__max_features": uniform(0.5, 0.5)
    },
    "bayes": {
        "model__n_estimators": Integer(50, 200),
        "model__max_samples": Real(0.5, 1.0),
        "model__max_features": Real(0.5, 1.0)
    },
    "hyper": {
        "model__n_estimators": hp.quniform("model__n_estimators", 50, 200, 1),
        "model__max_samples": hp.uniform("model__max_samples", 0.5, 1.0),
        "model__max_features": hp.uniform("model__max_features", 0.5, 1.0)
    },
    "optuna": {
        "model__n_estimators": ("int", 50, 200),
        "model__max_samples": ("float", 0.5, 1.0),
        "model__max_features": ("float", 0.5, 1.0)
    }
},

"Stacking Classifier": {
    "model": StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ("dt", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1))
        ],
        final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        n_jobs=-1
    ),
    "grid": {
        "model__final_estimator__C": [0.01, 0.1, 1, 10, 100],
        "model__rf__n_estimators": [50, 100, 200]
    },
    "random": {
        "model__final_estimator__C": loguniform(0.01, 100),
        "model__rf__n_estimators": randint(50, 201)
    },
    "bayes": {
        "model__final_estimator__C": Real(0.01, 100, prior="log-uniform"),
        "model__rf__n_estimators": Integer(50, 200)
    },
    "hyper": {
        "model__final_estimator__C": hp.loguniform("model__final_estimator__C", np.log(0.01), np.log(100)),
        "model__rf__n_estimators": hp.quniform("model__rf__n_estimators", 50, 200, 1)
    },
    "optuna": {
        "model__final_estimator__C": ("float_log", 0.01, 100),
        "model__rf__n_estimators": ("int", 50, 200)
    }
},

"Voting Classifier": {
    "model": VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ("dt", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1))
        ],
        voting="soft",
        n_jobs=-1
    ),
    "grid": {
        "model__lr__C": [0.01, 0.1, 1, 10, 100],
        "model__rf__n_estimators": [50, 100, 200]
    },
    "random": {
        "model__lr__C": loguniform(0.01, 100),
        "model__rf__n_estimators": randint(50, 201)
    },
    "bayes": {
        "model__lr__C": Real(0.01, 100, prior="log-uniform"),
        "model__rf__n_estimators": Integer(50, 200)
    },
    "hyper": {
        "model__lr__C": hp.loguniform("model__lr__C", np.log(0.01), np.log(100)),
        "model__rf__n_estimators": hp.quniform("model__rf__n_estimators", 50, 200, 1)
    },
    "optuna": {
        "model__lr__C": ("float_log", 0.01, 100),
        "model__rf__n_estimators": ("int", 50, 200)
    }
},

"CatBoost": {
    "model": CatBoostClassifier(**catboost_kwargs),
    "grid": {
        "model__depth": [4, 6, 8, 10],
        "model__iterations": [100, 200, 400],
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2]
    },
    "random": {
        "model__depth": randint(4, 11),
        "model__iterations": randint(100, 401),
        "model__learning_rate": loguniform(0.03, 0.2)
    },
    "bayes": {
        "model__depth": Integer(4, 10),
        "model__iterations": Integer(100, 400),
        "model__learning_rate": Real(0.03, 0.2, prior="log-uniform")
    },
    "hyper": {
        "model__depth": hp.quniform("model__depth", 4, 10, 1),
        "model__iterations": hp.quniform("model__iterations", 100, 400, 1),
        "model__learning_rate": hp.loguniform("model__learning_rate", np.log(0.03), np.log(0.2))
    },
    "optuna": {
        "model__depth": ("int", 4, 10),
        "model__iterations": ("int", 100, 400),
        "model__learning_rate": ("float_log", 0.03, 0.2)
    }
},

"XGBoost": {
    "model": XGBClassifier(**xgb_kwargs),
    "grid": {
        "model__n_estimators": [100, 200, 400],
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0]
    },
    "random": {
        "model__n_estimators": randint(100, 401),
        "model__max_depth": randint(3, 8),
        "model__learning_rate": loguniform(0.03, 0.2),
        "model__subsample": uniform(0.7, 0.3),
        "model__colsample_bytree": uniform(0.7, 0.3)
    },
    "bayes": {
        "model__n_estimators": Integer(100, 400),
        "model__max_depth": Integer(3, 7),
        "model__learning_rate": Real(0.03, 0.2, prior="log-uniform"),
        "model__subsample": Real(0.7, 1.0),
        "model__colsample_bytree": Real(0.7, 1.0)
    },
    "hyper": {
        "model__n_estimators": hp.quniform("model__n_estimators", 100, 400, 1),
        "model__max_depth": hp.quniform("model__max_depth", 3, 7, 1),
        "model__learning_rate": hp.loguniform("model__learning_rate", np.log(0.03), np.log(0.2)),
        "model__subsample": hp.uniform("model__subsample", 0.7, 1.0),
        "model__colsample_bytree": hp.uniform("model__colsample_bytree", 0.7, 1.0)
    },
    "optuna": {
        "model__n_estimators": ("int", 100, 400),
        "model__max_depth": ("int", 3, 7),
        "model__learning_rate": ("float_log", 0.03, 0.2),
        "model__subsample": ("float", 0.7, 1.0),
        "model__colsample_bytree": ("float", 0.7, 1.0)
    }
},

"LightGBM": {
    "model": LGBMClassifier(verbose=-1, random_state=RANDOM_STATE, n_jobs=-1),
    "grid": {
        "model__n_estimators": [100, 200, 400],
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__num_leaves": [15, 31, 63]
    },
    "random": {
        "model__n_estimators": randint(100, 401),
        "model__learning_rate": loguniform(0.03, 0.2),
        "model__num_leaves": randint(15, 64)
    },
    "bayes": {
        "model__n_estimators": Integer(100, 400),
        "model__learning_rate": Real(0.03, 0.2, prior="log-uniform"),
        "model__num_leaves": Integer(15, 63)
    },
    "hyper": {
        "model__n_estimators": hp.quniform("model__n_estimators", 100, 400, 1),
        "model__learning_rate": hp.loguniform("model__learning_rate", np.log(0.03), np.log(0.2)),
        "model__num_leaves": hp.quniform("model__num_leaves", 15, 63, 1)
    },
    "optuna": {
        "model__n_estimators": ("int", 100, 400),
        "model__learning_rate": ("float_log", 0.03, 0.2),
        "model__num_leaves": ("int", 15, 63)
    }
},

"Extra Trees": {
    "model": ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    "grid": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5, 10]
    },
    "random": {
        "model__n_estimators": randint(100, 301),
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": randint(2, 11)
    },
    "bayes": {
        "model__n_estimators": Integer(100, 300),
        "model__max_depth": Integer(5, 20),
        "model__min_samples_split": Integer(2, 10)
    },
    "hyper": {
        "model__n_estimators": hp.quniform("model__n_estimators", 100, 300, 1),
        "model__max_depth": hp.choice("model__max_depth", [None, 10, 20]),
        "model__min_samples_split": hp.quniform("model__min_samples_split", 2, 10, 1)
    },
    "optuna": {
        "model__n_estimators": ("int", 100, 300),
        "model__max_depth": ("int_or_none", 5, 20),
        "model__min_samples_split": ("int", 2, 10)
    }
},

"HistGradientBoosting": {
    "model": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    "grid": {
        "model__max_iter": [100, 200, 400],
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__l2_regularization": [0, 0.1, 1.0]
    },
    "random": {
        "model__max_iter": randint(100, 401),
        "model__learning_rate": loguniform(0.03, 0.2),
        "model__max_leaf_nodes": randint(15, 64),
        "model__l2_regularization": loguniform(1e-6, 10)
    },
    "bayes": {
        "model__max_iter": Integer(100, 400),
        "model__learning_rate": Real(0.03, 0.2, prior="log-uniform"),
        "model__max_leaf_nodes": Integer(15, 63),
        "model__l2_regularization": Real(1e-6, 10, prior="log-uniform")
    },
    "hyper": {
        "model__max_iter": hp.quniform("model__max_iter", 100, 400, 1),
        "model__learning_rate": hp.loguniform("model__learning_rate", np.log(0.03), np.log(0.2)),
        "model__max_leaf_nodes": hp.quniform("model__max_leaf_nodes", 15, 63, 1),
        "model__l2_regularization": hp.loguniform("model__l2_regularization", np.log(1e-6), np.log(10))
    },
    "optuna": {
        "model__max_iter": ("int", 100, 400),
        "model__learning_rate": ("float_log", 0.03, 0.2),
        "model__max_leaf_nodes": ("int", 15, 63),
        "model__l2_regularization": ("float_log", 1e-6, 10)
    }
},

"Ridge Classifier": {
    "model": RidgeClassifier(random_state=RANDOM_STATE),
    "grid": {
        "model__alpha": [0.001, 0.01, 0.1, 1, 10, 100]
    },
    "random": {
        "model__alpha": loguniform(0.001, 100)
    },
    "bayes": {
        "model__alpha": Real(0.001, 100, prior="log-uniform")
    },
    "hyper": {
        "model__alpha": hp.loguniform("model__alpha", np.log(0.001), np.log(100))
    },
    "optuna": {
        "model__alpha": ("float_log", 0.001, 100)
    }
}
}

assert len(tuning_configs) == 17, f"Expected 17 models, found {len(tuning_configs)}"

# ------------------------------------------------------------
# PIPELINE
# ------------------------------------------------------------
def make_tuning_pipeline(model):
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", clone(model))
    ])

# ------------------------------------------------------------
# TYPE CONVERSION HELPERS
# ------------------------------------------------------------
def clean_hyperopt_params(params):
    cleaned = {}
    integer_params = {
        "model__n_estimators",
        "model__max_depth",
        "model__min_samples_split",
        "model__n_neighbors",
        "model__p",
        "model__depth",
        "model__iterations",
        "model__rf__n_estimators",
        "model__max_iter",
        "model__max_leaf_nodes",
        "model__num_leaves"
    }
    for k, v in params.items():
        if k in integer_params and v is not None:
            cleaned[k] = int(round(v))
        else:
            cleaned[k] = v
    return cleaned

def optuna_params_from_trial(trial, specs):
    params = {}
    for name, spec in specs.items():
        kind = spec[0]
        if kind == "float_log":
            params[name] = trial.suggest_float(name, spec[1], spec[2], log=True)
        elif kind == "float":
            params[name] = trial.suggest_float(name, spec[1], spec[2])
        elif kind == "int":
            params[name] = trial.suggest_int(name, spec[1], spec[2])
        elif kind == "int_or_none":
            values = list(range(spec[1], spec[2] + 1)) + [None]
            params[name] = trial.suggest_categorical(name, values)
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec[1])
        else:
            raise ValueError(f"Unknown Optuna spec: {spec}")
    return params

# ------------------------------------------------------------
# FINAL TEST METRICS
# ------------------------------------------------------------
def final_test_metrics(fitted_model):
    y_pred = fitted_model.predict(X_test)

    return {
        "Test Accuracy": accuracy_score(y_test, y_pred) * 100,
        "Test Precision": precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        ) * 100,
        "Test Recall": recall_score(
            y_test, y_pred, average="weighted", zero_division=0
        ) * 100,
        "Test F1": f1_score(
            y_test, y_pred, average="weighted", zero_division=0
        ) * 100
    }

# ------------------------------------------------------------
# STORAGE
# ------------------------------------------------------------
tuning_results = []
best_models = {}
method_errors = []

# ------------------------------------------------------------
# RUN ALL 17 × 5 METHODS
# ------------------------------------------------------------
for model_name, cfg in tuning_configs.items():

    print("\n" + "=" * 100)
    print(f"MODEL: {model_name}")
    print("=" * 100)

    base_pipeline = make_tuning_pipeline(cfg["model"])

    # GPU models should not be duplicated across CV workers.
    gpu_model = model_name in {"CatBoost", "XGBoost"}
    search_jobs = 1 if gpu_model else -1

    # ========================================================
    # 1. RANDOMIZED SEARCH
    # ========================================================
    try:
        print("[1/5] RandomizedSearchCV...", end=" ")

        rs = RandomizedSearchCV(
            estimator=clone(base_pipeline),
            param_distributions=cfg["random"],
            n_iter=N_RANDOM,
            scoring=SCORING,
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=search_jobs,
            refit=True,
            return_train_score=False,
            error_score="raise"
        )

        rs.fit(X_train, y_train)

        test_metrics = final_test_metrics(rs.best_estimator_)

        tuning_results.append({
            "Model": model_name,
            "Method": "RandomizedSearchCV",
            "CV Accuracy": rs.best_score_ * 100,
            **test_metrics,
            "Best Params": rs.best_params_
        })
        best_models[(model_name, "RandomizedSearchCV")] = rs.best_estimator_

        print(f"DONE | CV={rs.best_score_ * 100:.2f}%")

    except Exception as e:
        method_errors.append({
            "Model": model_name,
            "Method": "RandomizedSearchCV",
            "Error": repr(e)
        })
        print("FAILED")

    # ========================================================
    # 2. GRID SEARCH
    # ========================================================
    try:
        print("[2/5] GridSearchCV...", end=" ")

        gs = GridSearchCV(
            estimator=clone(base_pipeline),
            param_grid=cfg["grid"],
            scoring=SCORING,
            cv=cv,
            n_jobs=search_jobs,
            refit=True,
            return_train_score=False,
            error_score="raise"
        )

        gs.fit(X_train, y_train)

        test_metrics = final_test_metrics(gs.best_estimator_)

        tuning_results.append({
            "Model": model_name,
            "Method": "GridSearchCV",
            "CV Accuracy": gs.best_score_ * 100,
            **test_metrics,
            "Best Params": gs.best_params_
        })
        best_models[(model_name, "GridSearchCV")] = gs.best_estimator_

        print(f"DONE | CV={gs.best_score_ * 100:.2f}%")

    except Exception as e:
        method_errors.append({
            "Model": model_name,
            "Method": "GridSearchCV",
            "Error": repr(e)
        })
        print("FAILED")

    # ========================================================
    # 3. HYPEROPT
    # ========================================================
    try:
        print("[3/5] Hyperopt...", end=" ")

        def hyperopt_objective(params):
            params = clean_hyperopt_params(params)
            clf = clone(base_pipeline)
            clf.set_params(**params)

            scores = cross_val_score(
                clf,
                X_train,
                y_train,
                cv=cv,
                scoring=SCORING,
                n_jobs=1 if gpu_model else -1,
                error_score="raise"
            )

            return {
                "loss": -float(scores.mean()),
                "status": STATUS_OK
            }

        trials = Trials()

        best_raw = fmin(
            fn=hyperopt_objective,
            space=cfg["hyper"],
            algo=tpe.suggest,
            max_evals=N_HYPEROPT,
            trials=trials,
            rstate=np.random.default_rng(RANDOM_STATE),
            show_progressbar=False
        )

        # Decode hp.choice indices into their actual values.
        best_params = space_eval(cfg["hyper"], best_raw)
        best_params = clean_hyperopt_params(best_params)

        ho_model = clone(base_pipeline)
        ho_model.set_params(**best_params)

        ho_cv = cross_val_score(
            ho_model,
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            n_jobs=1 if gpu_model else -1,
            error_score="raise"
        ).mean()

        ho_model.fit(X_train, y_train)
        test_metrics = final_test_metrics(ho_model)

        tuning_results.append({
            "Model": model_name,
            "Method": "Hyperopt",
            "CV Accuracy": ho_cv * 100,
            **test_metrics,
            "Best Params": best_params
        })
        best_models[(model_name, "Hyperopt")] = ho_model

        print(f"DONE | CV={ho_cv * 100:.2f}%")

    except Exception as e:
        method_errors.append({
            "Model": model_name,
            "Method": "Hyperopt",
            "Error": repr(e)
        })
        print("FAILED")

    # ========================================================
    # 4. BAYES SEARCH
    # ========================================================
    try:
        print("[4/5] BayesSearchCV...", end=" ")

        bs = BayesSearchCV(
            estimator=clone(base_pipeline),
            search_spaces=cfg["bayes"],
            n_iter=N_BAYES,
            scoring=SCORING,
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=1 if gpu_model else -1,
            refit=True,
            return_train_score=False
        )

        bs.fit(X_train, y_train)

        test_metrics = final_test_metrics(bs.best_estimator_)

        tuning_results.append({
            "Model": model_name,
            "Method": "BayesSearchCV",
            "CV Accuracy": bs.best_score_ * 100,
            **test_metrics,
            "Best Params": bs.best_params_
        })
        best_models[(model_name, "BayesSearchCV")] = bs.best_estimator_

        print(f"DONE | CV={bs.best_score_ * 100:.2f}%")

    except Exception as e:
        method_errors.append({
            "Model": model_name,
            "Method": "BayesSearchCV",
            "Error": repr(e)
        })
        print("FAILED")

    # ========================================================
    # 5. OPTUNA
    # ========================================================
    try:
        print("[5/5] Optuna...", end=" ")

        def optuna_objective(trial):
            params = optuna_params_from_trial(
                trial,
                cfg["optuna"]
            )

            clf = clone(base_pipeline)
            clf.set_params(**params)

            scores = cross_val_score(
                clf,
                X_train,
                y_train,
                cv=cv,
                scoring=SCORING,
                n_jobs=1 if gpu_model else -1,
                error_score="raise"
            )

            return float(scores.mean())

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
        )

        study.optimize(
            optuna_objective,
            n_trials=N_OPTUNA,
            show_progress_bar=False
        )

        optuna_model = clone(base_pipeline)
        optuna_model.set_params(**study.best_params)
        optuna_model.fit(X_train, y_train)

        test_metrics = final_test_metrics(optuna_model)

        tuning_results.append({
            "Model": model_name,
            "Method": "Optuna",
            "CV Accuracy": study.best_value * 100,
            **test_metrics,
            "Best Params": study.best_params
        })
        best_models[(model_name, "Optuna")] = optuna_model

        print(f"DONE | CV={study.best_value * 100:.2f}%")

    except Exception as e:
        method_errors.append({
            "Model": model_name,
            "Method": "Optuna",
            "Error": repr(e)
        })
        print("FAILED")

# ------------------------------------------------------------
# RESULTS
# ------------------------------------------------------------
table2_df = pd.DataFrame(tuning_results)

if not table2_df.empty:
    method_order = [
        "RandomizedSearchCV",
        "GridSearchCV",
        "Hyperopt",
        "BayesSearchCV",
        "Optuna"
    ]

    table2_df["Method"] = pd.Categorical(
        table2_df["Method"],
        categories=method_order,
        ordered=True
    )

    table2_df = table2_df.sort_values(
        ["Model", "Method"]
    ).reset_index(drop=True)

    table2_display = table2_df.copy()

    for col in [
        "CV Accuracy",
        "Test Accuracy",
        "Test Precision",
        "Test Recall",
        "Test F1"
    ]:
        table2_display[col] = table2_display[col].map(
            lambda x: f"{x:.2f}%"
        )

    print("\n" + "=" * 120)
    print("TABLE 2 — HYPERPARAMETER-TUNED ML RESULTS")
    print("=" * 120)
    display(table2_display)

print("\nGenerated results:", len(table2_df))
print("Expected maximum :", 17 * 5)

if len(table2_df) == 85:
    print("STATUS: 85/85 results generated successfully.")
else:
    print("WARNING: Some methods failed. See method_errors below.")

# ------------------------------------------------------------
# SELECT BEST METHOD USING CV ONLY
# ------------------------------------------------------------
if not table2_df.empty:
    best_method_per_model = (
        table2_df.loc[
            table2_df.groupby("Model")["CV Accuracy"].idxmax()
        ]
        .sort_values("CV Accuracy", ascending=False)
        .reset_index(drop=True)
    )

    print("\n" + "=" * 100)
    print("BEST TUNING METHOD PER MODEL — SELECTED USING CV ACCURACY")
    print("=" * 100)
    display(
        best_method_per_model[
            [
                "Model",
                "Method",
                "CV Accuracy",
                "Test Accuracy",
                "Test Precision",
                "Test Recall",
                "Test F1"
            ]
        ]
    )

# ------------------------------------------------------------
# ERROR REPORT
# ------------------------------------------------------------
method_errors_df = pd.DataFrame(method_errors)

if not method_errors_df.empty:
    print("\nOptimization errors:")
    display(method_errors_df)
else:
    print("\nNo optimization errors were recorded.")

# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------
table2_df.to_excel(
    "Table_2_Hyperparameter_Tuning_Results.xlsx",
    index=False
)

if not method_errors_df.empty:
    method_errors_df.to_excel(
        "Hyperparameter_Tuning_Errors.xlsx",
        index=False
    )

print("\nSaved:")
print(" - Table_2_Hyperparameter_Tuning_Results.xlsx")
if not method_errors_df.empty:
    print(" - Hyperparameter_Tuning_Errors.xlsx")


# %% Cell 17
# Download the hyperparameter-tuning results

table2_df.to_excel(
    "Table_2_Hyperparameter_Tuning_Results.xlsx",
    index=False
)

from google.colab import files
files.download("Table_2_Hyperparameter_Tuning_Results.xlsx")


# %% Cell 18
X_train
X_test
y_train
y_test


# %% Cell 19
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)


# %% Cell 20
# ============================================================
# NLP BASELINE EXPERIMENT
# ============================================================
# Models:
#
# 1. TF-IDF + Logistic Regression
# 2. TF-IDF + SVM
# 3. FastText + Random Forest
# 4. SBERT + Logistic Regression
# 5. SBERT + Random Forest
# 6. SBERT + XGBoost
# 7. SBERT + SVM
# 8. BERT
# 9. RoBERTa
# 10. DeBERTa
#
# Output:
# Model | Accuracy | Precision | Recall | F1-Score
#
# ============================================================


# ============================================================
# CELL 1: INSTALL REQUIRED LIBRARIES
# ============================================================

# NOTEBOOK COMMAND: !pip install -q \
    sentence-transformers \
    transformers \
    datasets \
    accelerate \
    gensim \
    xgboost


# ============================================================
# CELL 2: IMPORT LIBRARIES
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import gc
import numpy as np
import pandas as pd
import torch

from IPython.display import display

# ----------------------------
# Scikit-learn
# ----------------------------

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.svm import SVC

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ----------------------------
# XGBoost
# ----------------------------

from xgboost import XGBClassifier

# ----------------------------
# FastText
# ----------------------------

from gensim.models import FastText

# ----------------------------
# SBERT
# ----------------------------

from sentence_transformers import SentenceTransformer

# ----------------------------
# Hugging Face
# ----------------------------

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)


# ============================================================
# CELL 3: GPU CHECK
# ============================================================

print("=" * 80)
print("BASELINE NLP EXPERIMENT")
print("=" * 80)

GPU_AVAILABLE = torch.cuda.is_available()

print(
    f"GPU available: {GPU_AVAILABLE}"
)

if GPU_AVAILABLE:

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    device = "cuda"

else:

    print("Using CPU")

    device = "cpu"


# ============================================================
# CELL 4: CHECK YOUR PREPROCESSED DATA
# ============================================================
#
# Your previous preprocessing should already have:
#
# X_train
# X_test
# y_train
# y_test
#
# If your variable names are different, change them here.
#
# ============================================================

print("\n")

print("=" * 80)
print("DATA CHECK")
print("=" * 80)


required_variables = [

    "X_train",
    "X_test",
    "y_train",
    "y_test"

]


for variable in required_variables:

    if variable not in globals():

        raise NameError(
            f"{variable} was not found. "
            "Please run your preprocessing/train-test split code first."
        )


print(
    f"Training samples: {len(X_train)}"
)

print(
    f"Testing samples : {len(X_test)}"
)


# ============================================================
# CELL 5: ROW SERIALIZATION
# ============================================================

print("\n")

print("=" * 80)
print("STEP 1: ROW SERIALIZATION")
print("=" * 80)


def serialize_rows(X):

    # --------------------------------------------------------
    # If X is already a DataFrame
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # If X is already a Series
    # --------------------------------------------------------

    elif isinstance(X, pd.Series):

        serialized = X.astype(str)

    # --------------------------------------------------------
    # Otherwise convert to DataFrame
    # --------------------------------------------------------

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


# ------------------------------------------------------------
# Serialize training and testing rows
# ------------------------------------------------------------

X_train_text = serialize_rows(
    X_train
)

X_test_text = serialize_rows(
    X_test
)


print("\nExample serialized row:\n")

print(
    X_train_text[0]
)

print("\nRow serialization completed.")

print(
    f"Training text rows: {len(X_train_text)}"
)

print(
    f"Testing text rows: {len(X_test_text)}"
)


# ============================================================
# CELL 6: CONVERT LABELS TO NUMERIC
# ============================================================

y_train_np = np.asarray(
    y_train
)

y_test_np = np.asarray(
    y_test
)


# Make sure labels are integer
y_train_np = y_train_np.astype(int)

y_test_np = y_test_np.astype(int)


# ============================================================
# CELL 7: RESULTS STORAGE
# ============================================================

results = []


# ============================================================
# METRIC FUNCTION
# ============================================================

def calculate_metrics(
    model_name,
    y_true,
    y_pred
):

    accuracy = accuracy_score(
        y_true,
        y_pred
    ) * 100

    precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    ) * 100

    recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    ) * 100

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    ) * 100


    results.append({

        "Model": model_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1-Score": f1

    })


    print(
        f"{model_name}: Accuracy = {accuracy:.2f}%"
    )

    print(
        f"               Precision = {precision:.2f}%"
    )

    print(
        f"               Recall    = {recall:.2f}%"
    )

    print(
        f"               F1-Score  = {f1:.2f}%"
    )


# ============================================================
# STEP 2: TF-IDF MODELS
# ============================================================

print("\n")

print("=" * 80)
print("STEP 2: TF-IDF MODELS")
print("=" * 80)


# ------------------------------------------------------------
# TF-IDF
# ------------------------------------------------------------

tfidf = TfidfVectorizer(

    max_features=5000,

    ngram_range=(1, 2),

    min_df=1

)


X_train_tfidf = tfidf.fit_transform(
    X_train_text
)

X_test_tfidf = tfidf.transform(
    X_test_text
)


print(
    f"TF-IDF feature shape: {X_train_tfidf.shape}"
)


# ------------------------------------------------------------
# 1. TF-IDF + Logistic Regression
# ------------------------------------------------------------

print(
    "\nTraining: TF-IDF + Logistic Regression"
)


tfidf_lr = LogisticRegression(

    max_iter=1000,

    random_state=42

)


tfidf_lr.fit(

    X_train_tfidf,

    y_train_np

)


y_pred = tfidf_lr.predict(
    X_test_tfidf
)


calculate_metrics(

    "TF-IDF + Logistic Regression",

    y_test_np,

    y_pred

)


# ------------------------------------------------------------
# 2. TF-IDF + SVM
# ------------------------------------------------------------

print(
    "\nTraining: TF-IDF + SVM"
)


tfidf_svm = SVC(
    random_state=42
)


tfidf_svm.fit(

    X_train_tfidf,

    y_train_np

)


y_pred = tfidf_svm.predict(
    X_test_tfidf
)


calculate_metrics(

    "TF-IDF + SVM",

    y_test_np,

    y_pred

)


# Free TF-IDF memory
del X_train_tfidf
del X_test_tfidf
del tfidf

gc.collect()


# ============================================================
# STEP 3: FASTTEXT + RANDOM FOREST
# ============================================================

print("\n")

print("=" * 80)
print("STEP 3: FASTTEXT + RANDOM FOREST")
print("=" * 80)


print(
    "Training FastText..."
)


# ------------------------------------------------------------
# Tokenize text
# ------------------------------------------------------------

train_tokens = [

    text.lower().split()

    for text in X_train_text

]


test_tokens = [

    text.lower().split()

    for text in X_test_text

]


# ------------------------------------------------------------
# Train FastText
# ------------------------------------------------------------

fasttext_model = FastText(

    sentences=train_tokens,

    vector_size=100,

    window=5,

    min_count=1,

    workers=4,

    epochs=10,

    seed=42

)


# ------------------------------------------------------------
# Function to create sentence embeddings
# ------------------------------------------------------------

def fasttext_embeddings(
    tokenized_text,
    model
):

    embeddings = []


    for tokens in tokenized_text:

        vectors = []


        for token in tokens:

            if token in model.wv:

                vectors.append(
                    model.wv[token]
                )


        if len(vectors) > 0:

            sentence_vector = np.mean(
                vectors,
                axis=0
            )

        else:

            sentence_vector = np.zeros(
                model.vector_size
            )


        embeddings.append(
            sentence_vector
        )


    return np.array(
        embeddings
    )


print(
    "Creating FastText embeddings..."
)


X_train_fasttext = fasttext_embeddings(

    train_tokens,

    fasttext_model

)


X_test_fasttext = fasttext_embeddings(

    test_tokens,

    fasttext_model

)


print(
    f"FastText shape: {X_train_fasttext.shape}"
)


# ------------------------------------------------------------
# FastText + Random Forest
# ------------------------------------------------------------

print(
    "\nTraining: FastText + Random Forest"
)


fasttext_rf = RandomForestClassifier(

    n_estimators=100,

    random_state=42,

    n_jobs=-1

)


fasttext_rf.fit(

    X_train_fasttext,

    y_train_np

)


y_pred = fasttext_rf.predict(
    X_test_fasttext
)


calculate_metrics(

    "FastText + Random Forest",

    y_test_np,

    y_pred

)


# Free FastText memory
del X_train_fasttext
del X_test_fasttext
del fasttext_model
del train_tokens
del test_tokens

gc.collect()


# ============================================================
# STEP 4: SBERT EMBEDDINGS
# ============================================================

print("\n")

print("=" * 80)
print("STEP 4: SBERT EMBEDDINGS")
print("=" * 80)


print(
    f"SBERT device: {device}"
)


# ------------------------------------------------------------
# Load SBERT
# ------------------------------------------------------------

sbert = SentenceTransformer(

    "all-MiniLM-L6-v2",

    device=device

)


# ------------------------------------------------------------
# Training embeddings
# ------------------------------------------------------------

print(
    "\nCreating training SBERT embeddings..."
)


X_train_sbert = sbert.encode(

    X_train_text,

    batch_size=64,

    show_progress_bar=True,

    convert_to_numpy=True,

    normalize_embeddings=True

)


# ------------------------------------------------------------
# Testing embeddings
# ------------------------------------------------------------

print(
    "\nCreating testing SBERT embeddings..."
)


X_test_sbert = sbert.encode(

    X_test_text,

    batch_size=64,

    show_progress_bar=True,

    convert_to_numpy=True,

    normalize_embeddings=True

)


print(
    f"SBERT shape: {X_train_sbert.shape}"
)


# ============================================================
# 4. SBERT + LOGISTIC REGRESSION
# ============================================================

print(
    "\nTraining: SBERT + Logistic Regression"
)


sbert_lr = LogisticRegression(

    max_iter=1000,

    random_state=42

)


sbert_lr.fit(

    X_train_sbert,

    y_train_np

)


y_pred = sbert_lr.predict(
    X_test_sbert
)


calculate_metrics(

    "SBERT + Logistic Regression",

    y_test_np,

    y_pred

)


# ============================================================
# 5. SBERT + RANDOM FOREST
# ============================================================

print(
    "\nTraining: SBERT + Random Forest"
)


sbert_rf = RandomForestClassifier(

    n_estimators=100,

    random_state=42,

    n_jobs=-1

)


sbert_rf.fit(

    X_train_sbert,

    y_train_np

)


y_pred = sbert_rf.predict(
    X_test_sbert
)


calculate_metrics(

    "SBERT + Random Forest",

    y_test_np,

    y_pred

)


# ============================================================
# 6. SBERT + XGBOOST
# ============================================================

print(
    "\nTraining: SBERT + XGBoost"
)


sbert_xgb = XGBClassifier(

    n_estimators=100,

    max_depth=5,

    learning_rate=0.1,

    eval_metric="logloss",

    random_state=42,

    tree_method="hist",

    device="cuda" if GPU_AVAILABLE else "cpu"

)


sbert_xgb.fit(

    X_train_sbert,

    y_train_np

)


y_pred = sbert_xgb.predict(
    X_test_sbert
)


calculate_metrics(

    "SBERT + XGBoost",

    y_test_np,

    y_pred

)


# ============================================================
# 7. SBERT + SVM
# ============================================================

print(
    "\nTraining: SBERT + SVM"
)


sbert_svm = SVC(

    C=1.0,

    kernel="rbf",

    random_state=42

)


sbert_svm.fit(

    X_train_sbert,

    y_train_np

)


y_pred = sbert_svm.predict(
    X_test_sbert
)


calculate_metrics(

    "SBERT + SVM",

    y_test_np,

    y_pred

)


# ============================================================
# STEP 5: TRANSFORMER MODELS
# ============================================================

print("\n")

print("=" * 80)
print("STEP 5: TRANSFORMER MODELS")
print("=" * 80)


# ============================================================
# CREATE HUGGING FACE DATASETS
# ============================================================

train_df = pd.DataFrame({

    "text": X_train_text,

    "label": y_train_np

})


test_df = pd.DataFrame({

    "text": X_test_text,

    "label": y_test_np

})


train_dataset = Dataset.from_pandas(

    train_df,

    preserve_index=False

)


test_dataset = Dataset.from_pandas(

    test_df,

    preserve_index=False

)


# ============================================================
# TRANSFORMER METRICS
# ============================================================

def transformer_metrics(
    eval_pred
):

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


# ============================================================
# TRANSFORMER FUNCTION
# ============================================================

def run_transformer(

    model_name,

    display_name

):


    print("\n")

    print("=" * 80)

    print(
        f"TRAINING: {display_name}"
    )

    print("=" * 80)


    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(

        model_name

    )


    # --------------------------------------------------------
    # TOKENIZATION
    # --------------------------------------------------------

    def tokenize_function(
        examples
    ):

        return tokenizer(

            examples["text"],

            truncation=True,

            max_length=128

        )


    print(
        "Tokenizing training data..."
    )


    tokenized_train = train_dataset.map(

        tokenize_function,

        batched=True,

        remove_columns=["text"]

    )


    print(
        "Tokenizing testing data..."
    )


    tokenized_test = test_dataset.map(

        tokenize_function,

        batched=True,

        remove_columns=["text"]

    )


    # --------------------------------------------------------
    # DATA COLLATOR
    # --------------------------------------------------------

    data_collator = DataCollatorWithPadding(

        tokenizer=tokenizer

    )


    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    print(
        f"Loading {display_name}..."
    )


    model = AutoModelForSequenceClassification.from_pretrained(

        model_name,

        num_labels=2

    )


    # --------------------------------------------------------
    # TRAINING ARGUMENTS
    # --------------------------------------------------------
    #
    # IMPORTANT:
    #
    # fp16=False
    # bf16=False
    #
    # This fixes:
    #
    # ValueError:
    # Attempting to unscale FP16 gradients.
    #
    # --------------------------------------------------------

    training_args = TrainingArguments(

        output_dir=f"./results_{display_name}",

        eval_strategy="epoch",

        save_strategy="no",

        logging_strategy="epoch",

        learning_rate=2e-5,

        per_device_train_batch_size=4,

        per_device_eval_batch_size=8,

        num_train_epochs=2,

        weight_decay=0.01,

        report_to="none",

        fp16=False,

        bf16=False,

        dataloader_pin_memory=True,

        remove_unused_columns=True,

        load_best_model_at_end=False

    )


    # --------------------------------------------------------
    # TRAINER
    # --------------------------------------------------------

    trainer = Trainer(

        model=model,

        args=training_args,

        train_dataset=tokenized_train,

        eval_dataset=tokenized_test,

        processing_class=tokenizer,

        data_collator=data_collator,

        compute_metrics=transformer_metrics

    )


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print(
        f"\nStarting {display_name} training..."
    )


    trainer.train()


    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    print(
        f"\nEvaluating {display_name}..."
    )


    evaluation = trainer.evaluate()


    accuracy = (

        evaluation[
            "eval_accuracy"
        ] * 100

    )


    precision = (

        evaluation[
            "eval_precision"
        ] * 100

    )


    recall = (

        evaluation[
            "eval_recall"
        ] * 100

    )


    f1 = (

        evaluation[
            "eval_f1"
        ] * 100

    )


    print("\nResults:")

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


    # --------------------------------------------------------
    # ADD TO RESULTS
    # --------------------------------------------------------

    results.append({

        "Model": display_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1-Score": f1

    })


    # --------------------------------------------------------
    # CLEAN MEMORY
    # --------------------------------------------------------

    del trainer

    del model

    del tokenizer

    del tokenized_train

    del tokenized_test

    gc.collect()


    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ============================================================
# 8. BERT
# ============================================================

run_transformer(

    "bert-base-uncased",

    "BERT"

)


# ============================================================
# 9. RoBERTa
# ============================================================

run_transformer(

    "roberta-base",

    "RoBERTa"

)


# ============================================================
# 10. DeBERTa
# ============================================================

run_transformer(

    "microsoft/deberta-v3-base",

    "DeBERTa"

)


# ============================================================
# STEP 6: FINAL RESULTS TABLE
# ============================================================

print("\n")

print("=" * 100)

print(
    "FINAL NLP BASELINE RESULTS"
)

print("=" * 100)


results_df = pd.DataFrame(
    results
)


# ------------------------------------------------------------
# Format values
# ------------------------------------------------------------

results_display = results_df.copy()


for column in [

    "Accuracy",

    "Precision",

    "Recall",

    "F1-Score"

]:

    results_display[column] = (

        results_display[column]

        .apply(
            lambda x:
            f"{x:.2f}%"
        )

    )


# ------------------------------------------------------------
# Display
# ------------------------------------------------------------

display(
    results_display
)


# ============================================================
# STEP 7: SORT BY ACCURACY
# ============================================================

print("\n")

print("=" * 100)

print(
    "MODELS SORTED BY ACCURACY"
)

print("=" * 100)


results_sorted = results_df.sort_values(

    by="Accuracy",

    ascending=False

).reset_index(
    drop=True
)


results_sorted_display = results_sorted.copy()


for column in [

    "Accuracy",

    "Precision",

    "Recall",

    "F1-Score"

]:

    results_sorted_display[column] = (

        results_sorted_display[column]

        .apply(
            lambda x:
            f"{x:.2f}%"
        )

    )


display(
    results_sorted_display
)


# ============================================================
# STEP 8: SAVE RESULTS
# ============================================================

results_df.to_csv(

    "NLP_Baseline_Results.csv",

    index=False

)


results_df.to_excel(

    "NLP_Baseline_Results.xlsx",

    index=False

)


print("\n")

print("=" * 80)

print(
    "RESULTS SAVED"
)

print("=" * 80)

print(
    "NLP_Baseline_Results.csv"
)

print(
    "NLP_Baseline_Results.xlsx"
)


# ============================================================
# END
# ============================================================

print("\n")

print("=" * 80)

print(
    "BASELINE NLP EXPERIMENT COMPLETED"
)

print("=" * 80)


# %% Cell 21
# Download results as Excel (.xlsx)

results_df.to_excel(
    "NLP_Baseline_Results.xlsx",
    index=False
)

from google.colab import files

files.download("NLP_Baseline_Results.xlsx")


# %% Cell 22
# ================================================================
# ONE-CELL CODE
# NLP HYPERPARAMETER TUNING
#
# Models:
# 1. BERT
# 2. RoBERTa
# 3. DeBERTa
# 4. TF-IDF + Logistic Regression
# 5. TF-IDF + SVM
# 6. FastText + Random Forest
# 7. SBERT + Logistic Regression
# 8. SBERT + Random Forest
# 9. SBERT + XGBoost
# 10. SBERT + SVM
#
# Tuning:
# 1. Manual Tuning
# 2. RandomizedCV
# 3. GridSearchCV
# 4. SMBO/SKOPT
# 5. Optuna
# 6. Hyperopt
# ================================================================

# ------------------------------------------------
# 0. INSTALL REQUIRED LIBRARIES
# ------------------------------------------------

# NOTEBOOK COMMAND: !pip -q install scikit-optimize optuna hyperopt sentence-transformers gensim xgboost

# ------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------

import warnings
warnings.filterwarnings("ignore")

import time
import numpy as np
import pandas as pd

from IPython.display import display

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score
)

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.svm import SVC

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.base import clone

from skopt import BayesSearchCV

import optuna

from hyperopt import (
    fmin,
    tpe,
    hp,
    Trials,
    STATUS_OK
)

from gensim.models import FastText

from sentence_transformers import SentenceTransformer

from transformers import (
    AutoTokenizer,
    AutoModel
)

import torch

from xgboost import XGBClassifier


# ------------------------------------------------
# 2. BASIC SETTINGS
# ------------------------------------------------

RANDOM_STATE = 42

print("=" * 80)
print("NLP HYPERPARAMETER TUNING")
print("=" * 80)

print("GPU available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ------------------------------------------------
# 3. CHECK DATASET
# ------------------------------------------------

# Your dataframe should already exist as 'df'
#
# Required target column:
# Baldness

if "df" not in globals():
    raise NameError(
        "DataFrame 'df' was not found. "
        "Please load your dataset into a variable named df first."
    )

if "Baldness" not in df.columns:
    raise ValueError(
        "Column 'Baldness' was not found in your dataframe."
    )

print("\nDataset shape:", df.shape)

# ------------------------------------------------
# 4. TARGET + FEATURES
# ------------------------------------------------

y = df["Baldness"].copy()

X = df.drop(
    columns=["Baldness", "Id"],
    errors="ignore"
).copy()

# ------------------------------------------------
# 5. ROW SERIALIZATION
# ------------------------------------------------

print("\n" + "=" * 80)
print("STEP 1: ROW SERIALIZATION")
print("=" * 80)

def serialize_row(row):

    parts = []

    for column, value in row.items():

        # Convert missing values to text
        if pd.isna(value):
            value = "Unknown"

        parts.append(
            f"{column}: {value}"
        )

    return "; ".join(parts)


text_data = X.apply(
    serialize_row,
    axis=1
).values


print("\nExample serialized row:\n")
print(text_data[0])

# ------------------------------------------------
# 6. TRAIN / TEST SPLIT
# ------------------------------------------------

text_train, text_test, y_train, y_test = train_test_split(
    text_data,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining samples:", len(text_train))
print("Testing samples :", len(text_test))


# ================================================================
# 7. TF-IDF
# ================================================================

print("\n" + "=" * 80)
print("STEP 2: TF-IDF")
print("=" * 80)

tfidf = TfidfVectorizer(
    max_features=300,
    ngram_range=(1, 2),
    lowercase=True
)

X_train_tfidf = tfidf.fit_transform(text_train)
X_test_tfidf = tfidf.transform(text_test)

print("TF-IDF training shape:", X_train_tfidf.shape)


# ================================================================
# 8. FASTTEXT
# ================================================================

print("\n" + "=" * 80)
print("STEP 3: FASTTEXT")
print("=" * 80)

tokenized_train = [
    text.lower().split()
    for text in text_train
]

fasttext_model = FastText(
    sentences=tokenized_train,
    vector_size=100,
    window=5,
    min_count=1,
    workers=4,
    epochs=10,
    seed=RANDOM_STATE
)


def fasttext_embedding(texts):

    embeddings = []

    for text in texts:

        words = text.lower().split()

        vectors = [
            fasttext_model.wv[word]
            for word in words
            if word in fasttext_model.wv
        ]

        if len(vectors) == 0:
            embeddings.append(
                np.zeros(100)
            )
        else:
            embeddings.append(
                np.mean(vectors, axis=0)
            )

    return np.array(embeddings)


X_train_fasttext = fasttext_embedding(text_train)
X_test_fasttext = fasttext_embedding(text_test)

print(
    "FastText training shape:",
    X_train_fasttext.shape
)


# ================================================================
# 9. SBERT
# ================================================================

print("\n" + "=" * 80)
print("STEP 4: SBERT")
print("=" * 80)

device = "cuda" if torch.cuda.is_available() else "cpu"

sbert_model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device=device
)

print("SBERT device:", device)

X_train_sbert = sbert_model.encode(
    text_train,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True
)

X_test_sbert = sbert_model.encode(
    text_test,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True
)

print(
    "SBERT training shape:",
    X_train_sbert.shape
)


# ================================================================
# 10. BERT / RoBERTa / DeBERTa EMBEDDINGS
# ================================================================

print("\n" + "=" * 80)
print("STEP 5: BERT / RoBERTa / DeBERTa")
print("=" * 80)


def create_transformer_embeddings(
    model_name,
    train_texts,
    test_texts,
    batch_size=32,
    max_length=128
):

    print("\nLoading:", model_name)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    model = AutoModel.from_pretrained(
        model_name
    )

    model.to(device)
    model.eval()

    def encode_texts(texts):

        all_embeddings = []

        for start in range(
            0,
            len(texts),
            batch_size
        ):

            batch = texts[
                start:start + batch_size
            ]

            encoded = tokenizer(
                list(batch),
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )

            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            with torch.no_grad():

                outputs = model(
                    **encoded
                )

            token_embeddings = outputs.last_hidden_state

            attention_mask = encoded[
                "attention_mask"
            ]

            mask = attention_mask.unsqueeze(-1)

            pooled = (
                token_embeddings * mask
            ).sum(dim=1) / mask.sum(
                dim=1
            ).clamp(min=1e-9)

            all_embeddings.append(
                pooled.cpu().numpy()
            )

        return np.vstack(
            all_embeddings
        )

    train_embeddings = encode_texts(
        train_texts
    )

    test_embeddings = encode_texts(
        test_texts
    )

    # Free GPU memory
    del model
    del tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return (
        train_embeddings,
        test_embeddings
    )


# -------------------------------
# BERT
# -------------------------------

X_train_bert, X_test_bert = create_transformer_embeddings(
    "bert-base-uncased",
    text_train,
    text_test
)


# -------------------------------
# RoBERTa
# -------------------------------

X_train_roberta, X_test_roberta = create_transformer_embeddings(
    "roberta-base",
    text_train,
    text_test
)


# -------------------------------
# DeBERTa
# -------------------------------

X_train_deberta, X_test_deberta = create_transformer_embeddings(
    "microsoft/deberta-v3-base",
    text_train,
    text_test
)


# ================================================================
# 11. RESULT STORAGE
# ================================================================

results = []


# ================================================================
# 12. METRIC FUNCTION
# ================================================================

def calculate_metrics(
    model_name,
    tuning_method,
    model,
    X_train_data,
    X_test_data
):

    model.fit(
        X_train_data,
        y_train
    )

    predictions = model.predict(
        X_test_data
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    results.append([
        model_name,
        tuning_method,
        accuracy * 100,
        precision * 100,
        recall * 100,
        f1 * 100
    ])

    return accuracy


# ================================================================
# 13. GENERIC TUNING FUNCTION
# ================================================================

def tune_model(
    model_name,
    base_model,
    X_train_data,
    X_test_data,
    grid_params,
    skopt_params,
    optuna_space,
    hyperopt_space
):

    print("\n")
    print("=" * 80)
    print("MODEL:", model_name)
    print("=" * 80)


    # ============================================================
    # 1. MANUAL TUNING
    # ============================================================

    print("[1/6] Manual Tuning...")

    try:

        manual_params = {}

        for parameter, values in grid_params.items():

            manual_params[
                parameter
            ] = values[0]

        manual_model = clone(
            base_model
        )

        manual_model.set_params(
            **manual_params
        )

        calculate_metrics(
            model_name,
            "Manual Tuning",
            manual_model,
            X_train_data,
            X_test_data
        )

        print("DONE")

    except Exception as e:

        print("FAILED:", e)


    # ============================================================
    # 2. RANDOMIZED SEARCH
    # ============================================================

    print("[2/6] RandomizedCV...")

    try:

        random_search = RandomizedSearchCV(
            estimator=clone(base_model),
            param_distributions=grid_params,
            n_iter=3,
            cv=3,
            scoring="accuracy",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        random_search.fit(
            X_train_data,
            y_train
        )

        calculate_metrics(
            model_name,
            "RandomizedCV",
            random_search.best_estimator_,
            X_train_data,
            X_test_data
        )

        print(
            "DONE | Best:",
            random_search.best_params_
        )

    except Exception as e:

        print("FAILED:", e)


    # ============================================================
    # 3. GRID SEARCH
    # ============================================================

    print("[3/6] GridSearchCV...")

    try:

        grid_search = GridSearchCV(
            estimator=clone(base_model),
            param_grid=grid_params,
            cv=3,
            scoring="accuracy",
            n_jobs=-1
        )

        grid_search.fit(
            X_train_data,
            y_train
        )

        calculate_metrics(
            model_name,
            "GridSearchCV",
            grid_search.best_estimator_,
            X_train_data,
            X_test_data
        )

        print(
            "DONE | Best:",
            grid_search.best_params_
        )

    except Exception as e:

        print("FAILED:", e)


    # ============================================================
    # 4. SMBO / SKOPT
    # ============================================================

    print("[4/6] SMBO/SKOPT...")

    try:

        bayes_search = BayesSearchCV(
            estimator=clone(base_model),
            search_spaces=skopt_params,
            n_iter=3,
            cv=3,
            scoring="accuracy",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        bayes_search.fit(
            X_train_data,
            y_train
        )

        calculate_metrics(
            model_name,
            "SMBO/SKOPT",
            bayes_search.best_estimator_,
            X_train_data,
            X_test_data
        )

        print(
            "DONE | Best:",
            bayes_search.best_params_
        )

    except Exception as e:

        print("FAILED:", e)


    # ============================================================
    # 5. OPTUNA
    # ============================================================

    print("[5/6] Optuna...")

    try:

        def optuna_objective(trial):

            params = {}

            for parameter, values in optuna_space.items():

                params[
                    parameter
                ] = trial.suggest_categorical(
                    parameter,
                    values
                )

            model = clone(
                base_model
            )

            model.set_params(
                **params
            )

            score = cross_val_score(
                model,
                X_train_data,
                y_train,
                cv=3,
                scoring="accuracy",
                n_jobs=-1
            ).mean()

            return score


        study = optuna.create_study(
            direction="maximize"
        )

        study.optimize(
            optuna_objective,
            n_trials=3,
            show_progress_bar=False
        )

        optuna_model = clone(
            base_model
        )

        optuna_model.set_params(
            **study.best_params
        )

        calculate_metrics(
            model_name,
            "Optuna",
            optuna_model,
            X_train_data,
            X_test_data
        )

        print(
            "DONE | Best:",
            study.best_params
        )

    except Exception as e:

        print("FAILED:", e)


    # ============================================================
    # 6. HYPEROPT
    # ============================================================

    print("[6/6] Hyperopt...")

    try:

        def hyperopt_objective(params):

            model = clone(
                base_model
            )

            model.set_params(
                **params
            )

            score = cross_val_score(
                model,
                X_train_data,
                y_train,
                cv=3,
                scoring="accuracy",
                n_jobs=-1
            ).mean()

            return {
                "loss": -score,
                "status": STATUS_OK
            }


        trials = Trials()

        best = fmin(
            fn=hyperopt_objective,
            space=hyperopt_space,
            algo=tpe.suggest,
            max_evals=3,
            trials=trials,
            rstate=np.random.default_rng(
                RANDOM_STATE
            ),
            show_progressbar=False
        )


        # Convert Hyperopt indexes to actual values
        best_params = {}

        for parameter, values in grid_params.items():

            if parameter in best:

                index = int(
                    best[parameter]
                )

                best_params[
                    parameter
                ] = values[index]


        hyperopt_model = clone(
            base_model
        )

        hyperopt_model.set_params(
            **best_params
        )

        calculate_metrics(
            model_name,
            "Hyperopt",
            hyperopt_model,
            X_train_data,
            X_test_data
        )

        print(
            "DONE | Best:",
            best_params
        )

    except Exception as e:

        print("FAILED:", e)


# ================================================================
# 14. MODEL 1: BERT
# ================================================================

tune_model(

    "BERT",

    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ),

    X_train_bert,
    X_test_bert,

    {
        "C": [0.1, 1.0, 10.0]
    },

    {
        "C": (0.01, 10.0, "log-uniform")
    },

    {
        "C": [0.1, 1.0, 10.0]
    },

    {
        "C": hp.choice(
            "C",
            [0.1, 1.0, 10.0]
        )
    }
)


# ================================================================
# 15. MODEL 2: RoBERTa
# ================================================================

tune_model(

    "RoBERTa",

    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ),

    X_train_roberta,
    X_test_roberta,

    {
        "C": [0.1, 1.0, 10.0]
    },

    {
        "C": (0.01, 10.0, "log-uniform")
    },

    {
        "C": [0.1, 1.0, 10.0]
    },

    {
        "C": hp.choice(
            "C",
            [0.1, 1.0, 10.0]
        )
    }
)


# ================================================================
# 16. MODEL 3: DeBERTa
# ================================================================

tune_model(

    "DeBERTa",

    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ),

    X_train_deberta,
    X_test_deberta,

    {
        "C": [0.1, 1.0, 10.0]
    },

    {
        "C": (0.01, 10.0, "log-uniform")
    },

    {
        "C": [0.1, 1.0, 10.0]
    },

    {
        "C": hp.choice(
            "C",
            [0.1, 1.0, 10.0]
        )
    }
)


# ================================================================
# 17. MODEL 4: TF-IDF + LOGISTIC REGRESSION
# ================================================================

tune_model(

    "TF-IDF + Logistic Regression",

    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ),

    X_train_tfidf,
    X_test_tfidf,

    {
        "C": [0.1, 1.0, 10.0]
    },

    {
        "C": (0.01, 10.0, "log-uniform")
    },

    {
        "C": [0.1, 1.0, 10.0]
    },

    {
        "C": hp.choice(
            "C",
            [0.1, 1.0, 10.0]
        )
    }
)


# ================================================================
# 18. MODEL 5: TF-IDF + SVM
# ================================================================

tune_model(

    "TF-IDF + SVM",

    SVC(
        probability=True,
        random_state=RANDOM_STATE
    ),

    X_train_tfidf,
    X_test_tfidf,

    {
        "C": [0.1, 1.0, 10.0],
        "kernel": ["linear", "rbf"]
    },

    {
        "C": (0.01, 10.0, "log-uniform"),
        "kernel": ["linear", "rbf"]
    },

    {
        "C": [0.1, 1.0, 10.0],
        "kernel": ["linear", "rbf"]
    },

    {
        "C": hp.choice(
            "C",
            [0.1, 1.0, 10.0]
        ),
        "kernel": hp.choice(
            "kernel",
            ["linear", "rbf"]
        )
    }
)


# ================================================================
# 19. MODEL 6: FASTTEXT + RANDOM FOREST
# ================================================================

tune_model(

    "FastText + Random Forest",

    RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    X_train_fasttext,
    X_test_fasttext,

    {
        "n_estimators": [50, 100],
        "max_depth": [None, 10, 20]
    },

    {
        "n_estimators": (50, 150),
        "max_depth": (5, 25)
    },

    {
        "n_estimators": [50, 100],
        "max_depth": [None, 10, 20]
    },

    {
        "n_estimators": hp.choice(
            "n_estimators",
            [50, 100]
        ),
        "max_depth": hp.choice(
            "max_depth",
            [None, 10, 20]
        )
    }
)


# ================================================================
# 20. MODEL 7: SBERT + LOGISTIC REGRESSION
# ================================================================

tune_model(

    "SBERT + Logistic Regression",

    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ),

    X_train_sbert,
    X_test_sbert,

    {
        "C": [0.1, 1.0, 10.0]
    },

    {
        "C": (0.01, 10.0, "log-uniform")
    },

    {
        "C": [0.1, 1.0, 10.0]
    },

    {
        "C": hp.choice(
            "C",
            [0.1, 1.0, 10.0]
        )
    }
)


# ================================================================
# 21. MODEL 8: SBERT + RANDOM FOREST
# ================================================================

tune_model(

    "SBERT + Random Forest",

    RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    X_train_sbert,
    X_test_sbert,

    {
        "n_estimators": [50, 100],
        "max_depth": [None, 10, 20]
    },

    {
        "n_estimators": (50, 150),
        "max_depth": (5, 25)
    },

    {
        "n_estimators": [50, 100],
        "max_depth": [None, 10, 20]
    },

    {
        "n_estimators": hp.choice(
            "n_estimators",
            [50, 100]
        ),
        "max_depth": hp.choice(
            "max_depth",
            [None, 10, 20]
        )
    }
)


# ================================================================
# 22. MODEL 9: SBERT + XGBOOST
# ================================================================

tune_model(

    "SBERT + XGBoost",

    XGBClassifier(
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    X_train_sbert,
    X_test_sbert,

    {
        "n_estimators": [50, 100],
        "learning_rate": [0.01, 0.1],
        "max_depth": [3, 6]
    },

    {
        "n_estimators": (50, 150),
        "learning_rate": (0.01, 0.2, "log-uniform"),
        "max_depth": (3, 8)
    },

    {
        "n_estimators": [50, 100],
        "learning_rate": [0.01, 0.1],
        "max_depth": [3, 6]
    },

    {
        "n_estimators": hp.choice(
            "n_estimators",
            [50, 100]
        ),
        "learning_rate": hp.choice(
            "learning_rate",
            [0.01, 0.1]
        ),
        "max_depth": hp.choice(
            "max_depth",
            [3, 6]
        )
    }
)


# ================================================================
# 23. MODEL 10: SBERT + SVM
# ================================================================

tune_model(

    "SBERT + SVM",

    SVC(
        probability=True,
        random_state=RANDOM_STATE
    ),

    X_train_sbert,
    X_test_sbert,

    {
        "C": [0.1, 1.0, 10.0],
        "kernel": ["linear", "rbf"]
    },

    {
        "C": (0.01, 10.0, "log-uniform"),
        "kernel": ["linear", "rbf"]
    },

    {
        "C": [0.1, 1.0, 10.0],
        "kernel": ["linear", "rbf"]
    },

    {
        "C": hp.choice(
            "C",
            [0.1, 1.0, 10.0]
        ),
        "kernel": hp.choice(
            "kernel",
            ["linear", "rbf"]
        )
    }
)


# ================================================================
# 24. FINAL RESULT TABLE
# ================================================================

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Tuning Method",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score"
    ]
)


# Round metrics
results_df[
    ["Accuracy", "Precision", "Recall", "F1-score"]
] = results_df[
    ["Accuracy", "Precision", "Recall", "F1-score"]
].round(2)


# ================================================================
# 25. DISPLAY FINAL TABLE
# ================================================================

print("\n")
print("=" * 100)
print("FINAL NLP HYPERPARAMETER TUNING RESULTS")
print("=" * 100)

display(
    results_df
)


# ================================================================
# 26. PIVOT TABLE
# ================================================================

print("\n")
print("=" * 100)
print("ACCURACY COMPARISON")
print("=" * 100)

accuracy_table = results_df.pivot(
    index="Model",
    columns="Tuning Method",
    values="Accuracy"
)

display(
    accuracy_table.round(2)
)


# ================================================================
# 27. SAVE RESULT
# ================================================================

results_df.to_excel(
    "NLP_Hyperparameter_Tuning_Results.xlsx",
    index=False
)

print(
    "\nResult saved as:"
    " NLP_Hyperparameter_Tuning_Results.xlsx"
)

print("\nCompleted.")


# %% Cell 23
# ================================================================
# FIX COLAB ENVIRONMENT
# Run this cell ONCE before running the 8 LLM experiment
# ================================================================

# NOTEBOOK COMMAND: !pip uninstall -y torchao -q
# NOTEBOOK COMMAND: !pip install -U torchao -q

print("torchao installation completed.")
print("IMPORTANT: Restart the Colab runtime now.")


# %% Cell 24
fp16=True
bf16=False


# %% Cell 25
print("===== CURRENT VARIABLES =====")

for name in [
    "X_train", "X_test",
    "x_train", "x_test",
    "X_train_text", "X_test_text",
    "y_train", "y_test",
    "Y_train", "Y_test",
    "train_df", "test_df",
    "df"
]:
    if name in globals():
        obj = globals()[name]

        print(
            f"{name:15s} | "
            f"type={type(obj).__name__:15s} | "
            f"shape={getattr(obj, 'shape', 'N/A')}"
        )

print("\n===== TRAIN_DF COLUMNS =====")

if "train_df" in globals():
    print(train_df.columns.tolist())

print("\n===== TEST_DF COLUMNS =====")

if "test_df" in globals():
    print(test_df.columns.tolist())

print("\n===== TARGET VARIABLES =====")

for name in ["y_train", "y_test", "Y_train", "Y_test"]:
    if name in globals():
        obj = globals()[name]
        print(name, "shape =", getattr(obj, "shape", "N/A"))
        print("first 10:", np.array(obj)[:10])


# %% Cell 26
# ================================================================
# 8 LLM DEFAULT / BASELINE EXPERIMENT
# ================================================================
# Uses EXISTING preprocessed variables:
#
# X_train : 7000 x 11
# X_test  : 3000 x 11
# y_train : 7000
# y_test  : 3000
#
# NO REDUNDANT PREPROCESSING
# NO NEW TRAIN/TEST SPLIT
# NO HYPERPARAMETER SEARCH
#
# Models:
#   1-6 : Qwen/Qwen2.5-0.5B-Instruct
#   7-8 : TinyLlama/TinyLlama-1.1B-Chat-v1.0
#
# LoRA is used because full fine-tuning TinyLlama 1.1B
# is not practical on a Tesla T4.
# The SAME fixed LoRA configuration is used for all models.
# ================================================================


# ================================================================
# 1. INSTALL REQUIRED LIBRARIES
# ================================================================

# NOTEBOOK COMMAND: !pip -q install peft openpyxl


# ================================================================
# 2. IMPORT LIBRARIES
# ================================================================

import os
import gc
import warnings
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader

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
from google.colab import files

warnings.filterwarnings("ignore")


# ================================================================
# 3. GPU CHECK
# ================================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 80)
print("8 LLM DEFAULT / BASELINE EXPERIMENT")
print("=" * 80)

print("GPU Available :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU Name      :", torch.cuda.get_device_name(0))

    total_memory = (
        torch.cuda.get_device_properties(0).total_memory
        / (1024 ** 3)
    )

    print(f"GPU Memory    : {total_memory:.2f} GB")

else:
    print("WARNING: GPU not available.")
    print("The experiment will run on CPU.")


# ================================================================
# 4. CHECK EXISTING PREPROCESSED DATA
# ================================================================

print("\n" + "=" * 80)
print("CHECKING EXISTING PREPROCESSED DATA")
print("=" * 80)


required_variables = [
    "X_train",
    "X_test",
    "y_train",
    "y_test"
]

missing_variables = [
    var for var in required_variables
    if var not in globals()
]

if missing_variables:

    raise NameError(
        "The following required variables were not found:\n"
        + str(missing_variables)
        + "\n\n"
        "Run your previous preprocessing/splitting cells first."
    )


print("X_train shape :", X_train.shape)
print("X_test shape  :", X_test.shape)
print("y_train shape :", y_train.shape)
print("y_test shape  :", y_test.shape)


# ================================================================
# 5. USE EXISTING FEATURES
# ================================================================

# IMPORTANT:
# X_train is your already-preprocessed 11-feature DataFrame.
# We do NOT preprocess it again.

if not isinstance(X_train, pd.DataFrame):

    raise TypeError(
        "X_train must be a pandas DataFrame."
    )

if not isinstance(X_test, pd.DataFrame):

    raise TypeError(
        "X_test must be a pandas DataFrame."
    )


FEATURES = list(X_train.columns)

print("\nFeatures used for LLM serialization:")

for feature in FEATURES:
    print(" -", feature)


# ================================================================
# 6. PREPARE LABELS
# ================================================================

train_labels = np.asarray(y_train).astype(int)
test_labels = np.asarray(y_test).astype(int)

print("\nTraining labels:", len(train_labels))
print("Testing labels :", len(test_labels))

print(
    "\nTraining class distribution:"
)

print(
    pd.Series(train_labels).value_counts().sort_index()
)

print(
    "\nTesting class distribution:"
)

print(
    pd.Series(test_labels).value_counts().sort_index()
)


# ================================================================
# 7. SERIALIZATION FUNCTIONS
# ================================================================

def clean_value(value):

    if pd.isna(value):
        return "Unknown"

    return str(value)


# ------------------------------------------------
# BASELINE
# ------------------------------------------------

def serialize_baseline(row):

    parts = []

    for feature in FEATURES:

        value = clean_value(row[feature])

        parts.append(
            f"{feature}: {value}"
        )

    return "; ".join(parts)


# ------------------------------------------------
# HUMAN READABLE
# ------------------------------------------------

def serialize_human(row):

    parts = []

    for feature in FEATURES:

        value = clean_value(row[feature])

        parts.append(
            f"The patient's {feature} is {value}"
        )

    return ". ".join(parts) + "."


# ------------------------------------------------
# FEATURE KNOWLEDGE
# ------------------------------------------------

KNOWLEDGE = {

    "Genetics":
        "represents hereditary influence related to baldness",

    "Hormonal Changes":
        "represents hormonal factors that may affect hair loss",

    "Medical Conditions":
        "represents health conditions that may affect hair loss",

    "Medications & Treatments":
        "represents treatments or medicines that may influence hair condition",

    "Nutritional Deficiencies":
        "represents lack of nutrients that may affect hair health",

    "Stress":
        "represents psychological or physical stress that may contribute to hair loss",

    "Age":
        "represents the age of the person and may be associated with baldness",

    "Poor Hair Care Habits":
        "represents hair-care behaviors that may affect hair health",

    "Environmental Factors":
        "represents environmental conditions that may affect hair health",

    "Smoking":
        "represents smoking behavior that may negatively affect hair health",

    "Weight Loss":
        "represents weight reduction that may be associated with physiological or nutritional changes"
}


def serialize_knowledge(row):

    parts = []

    for feature in FEATURES:

        value = clean_value(row[feature])

        explanation = KNOWLEDGE.get(
            feature,
            "represents a factor related to hair health"
        )

        parts.append(
            f"{feature} {explanation}. "
            f"The observed value is {value}."
        )

    return " ".join(parts)


# ------------------------------------------------
# HUMAN + KNOWLEDGE
# ------------------------------------------------

def serialize_human_knowledge(row):

    human_part = serialize_human(row)

    knowledge_part = serialize_knowledge(row)

    return (
        human_part
        + " "
        + knowledge_part
    )


# ------------------------------------------------
# NUMERIC FEATURE KNOWLEDGE
# ------------------------------------------------

def serialize_numeric_knowledge(row):

    parts = []

    for feature in FEATURES:

        value = clean_value(row[feature])

        if feature.lower() == "age".lower():

            parts.append(
                f"Age is a numerical demographic feature. "
                f"The observed age value is {value}."
            )

        else:

            explanation = KNOWLEDGE.get(
                feature,
                "represents a factor related to hair health"
            )

            parts.append(
                f"{feature} {explanation}. "
                f"The observed value is {value}."
            )

    return " ".join(parts)


# ------------------------------------------------
# TERSE
# ------------------------------------------------

def serialize_terse(row):

    parts = []

    for feature in FEATURES:

        value = clean_value(row[feature])

        parts.append(
            f"{feature}={value}"
        )

    return " | ".join(parts)


# ================================================================
# 8. SERIALIZATION EXAMPLES
# ================================================================

print("\n" + "=" * 80)
print("SERIALIZATION EXAMPLES")
print("=" * 80)

example_row = X_train.iloc[0]

print("\nBASELINE:")
print(
    serialize_baseline(example_row)
)

print("\nHUMAN-READABLE:")
print(
    serialize_human(example_row)
)

print("\nFEATURE KNOWLEDGE:")
print(
    serialize_knowledge(example_row)
)

print("\nHUMAN + KNOWLEDGE:")
print(
    serialize_human_knowledge(example_row)
)

print("\nNUMERIC KNOWLEDGE:")
print(
    serialize_numeric_knowledge(example_row)
)

print("\nTERSE:")
print(
    serialize_terse(example_row)
)


# ================================================================
# 9. DEFINE 8 LLM EXPERIMENTS
# ================================================================

experiments = [

    {
        "id": "LLM 1",
        "name": "Qwen Baseline",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "serialization": serialize_baseline
    },

    {
        "id": "LLM 2",
        "name": "Qwen + Human-Readable Serialization",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "serialization": serialize_human
    },

    {
        "id": "LLM 3",
        "name": "Qwen + Feature Knowledge Augmentation",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "serialization": serialize_knowledge
    },

    {
        "id": "LLM 4",
        "name": "Qwen + Human-Readable + Knowledge",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "serialization": serialize_human_knowledge
    },

    {
        "id": "LLM 5",
        "name": "Qwen + Numeric Feature Knowledge",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "serialization": serialize_numeric_knowledge
    },

    {
        "id": "LLM 6",
        "name": "Qwen + Standard Terse Serialization",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "serialization": serialize_terse
    },

    {
        "id": "LLM 7",
        "name": "TinyLlama + Human-Readable Serialization",
        "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "serialization": serialize_human
    },

    {
        "id": "LLM 8",
        "name": "TinyLlama + Feature Knowledge Augmentation",
        "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "serialization": serialize_knowledge
    }
]


# ================================================================
# 10. PYTORCH TEXT DATASET
# ================================================================

class TextClassificationDataset(Dataset):

    def __init__(
        self,
        texts,
        labels,
        tokenizer,
        max_length=256
    ):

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

            "input_ids":
                encoding["input_ids"].squeeze(0),

            "attention_mask":
                encoding["attention_mask"].squeeze(0),

            "labels":
                torch.tensor(
                    self.labels[index],
                    dtype=torch.long
                )
        }


# ================================================================
# 11. FIXED LORA CONFIGURATION
# ================================================================

# Same configuration for every model.
# No hyperparameter search/tuning.

LORA_CONFIG_QWEN = LoraConfig(

    task_type=TaskType.SEQ_CLS,

    r=8,

    lora_alpha=16,

    lora_dropout=0.05,

    target_modules=[
        "q_proj",
        "v_proj"
    ],

    bias="none"
)


LORA_CONFIG_LLAMA = LoraConfig(

    task_type=TaskType.SEQ_CLS,

    r=8,

    lora_alpha=16,

    lora_dropout=0.05,

    target_modules=[
        "q_proj",
        "v_proj"
    ],

    bias="none"
)


# ================================================================
# 12. TRAINING FUNCTION
# ================================================================

def train_and_evaluate(
    model_name,
    train_texts,
    test_texts,
    train_labels,
    test_labels
):

    print("\n" + "=" * 80)
    print("MODEL:", model_name)
    print("=" * 80)

    # ------------------------------------------------
    # TOKENIZER
    # ------------------------------------------------

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True
    )

    if tokenizer.pad_token is None:

        if tokenizer.eos_token is not None:

            tokenizer.pad_token = tokenizer.eos_token

        else:

            tokenizer.add_special_tokens(
                {
                    "pad_token": "[PAD]"
                }
            )


    # ------------------------------------------------
    # DATASETS
    # ------------------------------------------------

    print("Creating datasets...")

    train_dataset = TextClassificationDataset(
        train_texts,
        train_labels,
        tokenizer,
        max_length=256
    )

    test_dataset = TextClassificationDataset(
        test_texts,
        test_labels,
        tokenizer,
        max_length=256
    )


    # ------------------------------------------------
    # DATALOADERS
    # ------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0
    )


    # ------------------------------------------------
    # MODEL
    # ------------------------------------------------

    print("Loading model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        torch_dtype=torch.float32
    )

    model.config.pad_token_id = (
        tokenizer.pad_token_id
    )


    # ------------------------------------------------
    # RESIZE TOKEN EMBEDDINGS IF NECESSARY
    # ------------------------------------------------

    if (
        len(tokenizer)
# NOTEBOOK COMMAND:         != model.get_input_embeddings().num_embeddings
    ):

        model.resize_token_embeddings(
            len(tokenizer)
        )


    # ------------------------------------------------
    # APPLY LoRA
    # ------------------------------------------------

    print("Applying fixed LoRA configuration...")

    if "Qwen" in model_name:

        lora_config = LORA_CONFIG_QWEN

    else:

        lora_config = LORA_CONFIG_LLAMA


    model = get_peft_model(
        model,
        lora_config
    )


    print("\nTrainable parameters:")

    model.print_trainable_parameters()


    # ------------------------------------------------
    # MOVE TO GPU
    # ------------------------------------------------

    model.to(device)


    # ------------------------------------------------
    # OPTIMIZER
    # ------------------------------------------------

    optimizer = torch.optim.AdamW(
        filter(
            lambda parameter:
            parameter.requires_grad,
            model.parameters()
        ),
        lr=5e-5
    )


    # ------------------------------------------------
    # TRAINING
    # ------------------------------------------------

    print("\nTraining...")

    model.train()

    epochs = 1

    for epoch in range(epochs):

        total_loss = 0.0

        for batch_number, batch in enumerate(
            train_loader
        ):

            input_ids = (
                batch["input_ids"]
                .to(device)
            )

            attention_mask = (
                batch["attention_mask"]
                .to(device)
            )

            labels = (
                batch["labels"]
                .to(device)
            )


            optimizer.zero_grad(
                set_to_none=True
            )


            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )


            loss = outputs.loss

            loss.backward()

            optimizer.step()

            total_loss += loss.item()


            if (
                (batch_number + 1) % 250 == 0
            ):

                print(
                    f"Epoch {epoch + 1} | "
                    f"Batch {batch_number + 1}/"
                    f"{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )


        average_loss = (
            total_loss
            / len(train_loader)
        )


        print(
            f"\nEpoch {epoch + 1} completed | "
            f"Average Loss: {average_loss:.4f}"
        )


    # ====================================================
    # EVALUATION
    # ====================================================

    print("\nEvaluating...")

    model.eval()

    predictions = []
    true_labels = []


    with torch.no_grad():

        for batch in test_loader:

            input_ids = (
                batch["input_ids"]
                .to(device)
            )

            attention_mask = (
                batch["attention_mask"]
                .to(device)
            )

            labels = batch["labels"]


            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )


            batch_predictions = torch.argmax(
                outputs.logits,
                dim=1
            )


            predictions.extend(
                batch_predictions
                .cpu()
                .numpy()
                .tolist()
            )


            true_labels.extend(
                labels
                .numpy()
                .tolist()
            )


    # ====================================================
    # METRICS
    # ====================================================

    accuracy = accuracy_score(
        true_labels,
        predictions
    )

    precision = precision_score(
        true_labels,
        predictions,
        average="binary",
        zero_division=0
    )

    recall = recall_score(
        true_labels,
        predictions,
        average="binary",
        zero_division=0
    )

    f1 = f1_score(
        true_labels,
        predictions,
        average="binary",
        zero_division=0
    )


    print("\n" + "-" * 60)

    print(
        f"Accuracy : {accuracy * 100:.2f}%"
    )

    print(
        f"Precision: {precision * 100:.2f}%"
    )

    print(
        f"Recall   : {recall * 100:.2f}%"
    )

    print(
        f"F1-score : {f1 * 100:.2f}%"
    )

    print("-" * 60)


    # ====================================================
    # CLEAN MEMORY
    # ====================================================

    del model
    del tokenizer
    del train_dataset
    del test_dataset
    del train_loader
    del test_loader
    del optimizer

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

        torch.cuda.ipc_collect()


    return (
        accuracy,
        precision,
        recall,
        f1
    )


# ================================================================
# 13. RUN ALL 8 LLM EXPERIMENTS
# ================================================================

results = []


for experiment in experiments:

    print("\n\n")

    print("=" * 80)
    print(
        f"{experiment['id']}: "
        f"{experiment['name']}"
    )
    print("=" * 80)

    print(
        "Base model:",
        experiment["model"]
    )


    try:

        # ------------------------------------------------
        # SERIALIZE EXISTING X_train / X_test
        # ------------------------------------------------

        print("\nCreating LLM text inputs...")

        train_texts = [

            experiment["serialization"](row)

            for _, row
            in X_train.iterrows()

        ]


        test_texts = [

            experiment["serialization"](row)

            for _, row
            in X_test.iterrows()

        ]


        print(
            "Training text samples:",
            len(train_texts)
        )

        print(
            "Testing text samples :",
            len(test_texts)
        )


        # ------------------------------------------------
        # TRAIN + EVALUATE
        # ------------------------------------------------

        (
            accuracy,
            precision,
            recall,
            f1
        ) = train_and_evaluate(

            model_name=experiment["model"],

            train_texts=train_texts,

            test_texts=test_texts,

            train_labels=train_labels,

            test_labels=test_labels
        )


        # ------------------------------------------------
        # SAVE RESULT
        # ------------------------------------------------

        results.append({

            "Model ID":
                experiment["id"],

            "Model Name":
                experiment["name"],

            "Base LLM":
                experiment["model"],

            "Accuracy":
                accuracy,

            "Precision":
                precision,

            "Recall":
                recall,

            "F1-score":
                f1

        })


    except Exception as error:

        print("\n" + "=" * 80)
        print(
            f"{experiment['id']} FAILED"
        )
        print("=" * 80)

        print(
            "Error:",
            repr(error)
        )


        results.append({

            "Model ID":
                experiment["id"],

            "Model Name":
                experiment["name"],

            "Base LLM":
                experiment["model"],

            "Accuracy":
                "FAILED",

            "Precision":
                "FAILED",

            "Recall":
                "FAILED",

            "F1-score":
                "FAILED"

        })


        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

            torch.cuda.ipc_collect()


# ================================================================
# 14. FINAL RESULTS TABLE
# ================================================================

results_df = pd.DataFrame(
    results
)


print("\n\n")

print("=" * 110)

print(
    "FINAL 8 LLM RESULTS "
    "- DEFAULT / NO HYPERPARAMETER TUNING"
)

print("=" * 110)


# Create percentage display copy
display_df = results_df.copy()


for column in [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score"
]:

    display_df[column] = display_df[
        column
    ].apply(

        lambda x:
        f"{x * 100:.2f}%"
        if isinstance(x, (float, np.floating))
        else x

    )


display(display_df)


# ================================================================
# 15. SAVE EXCEL FILE
# ================================================================

output_file = (
    "/content/LLM_Default_Results.xlsx"
)


# Save actual decimal values to Excel
# e.g. 0.85 instead of "85%"
results_df.to_excel(
    output_file,
    index=False
)


print("\n" + "=" * 100)

print("EXCEL FILE CREATED")

print("=" * 100)

print(
    "File:",
    output_file
)


# ================================================================
# 16. DOWNLOAD EXCEL
# ================================================================

print("\nStarting Excel download...")

files.download(
    output_file
)


# ================================================================
# 17. COMPLETION
# ================================================================

print("\n" + "=" * 100)

print(
    "8 LLM DEFAULT EXPERIMENT COMPLETED"
)

print("=" * 100)


# %% Cell 27
# ================================================================
# CELL 1
# 6 QWEN LLM DEFAULT / BASELINE EXPERIMENT
# ================================================================
#
# Models:
#   LLM 1: Qwen Baseline
#   LLM 2: Qwen + Human-Readable Serialization
#   LLM 3: Qwen + Feature Knowledge Augmentation
#   LLM 4: Qwen + Human-Readable + Knowledge
#   LLM 5: Qwen + Numeric Feature Knowledge
#   LLM 6: Qwen + Standard Terse Serialization
#
# Uses EXISTING:
#   X_train : 7000 x 11
#   X_test  : 3000 x 11
#   y_train : 7000
#   y_test  : 3000
#
# No new preprocessing
# No new train/test split
# No hyperparameter tuning
# FP32 training - NO fp16/bf16
# Fixed LoRA configuration
# ================================================================


# ================================================================
# 1. INSTALL
# ================================================================

# NOTEBOOK COMMAND: !pip -q install -U peft openpyxl


# ================================================================
# 2. IMPORTS
# ================================================================

import os
import gc
import warnings
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader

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


# ================================================================
# 3. GPU
# ================================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 90)
print("CELL 1 - 6 QWEN LLM EXPERIMENT")
print("=" * 90)

print("GPU Available :", torch.cuda.is_available())

if torch.cuda.is_available():

    print(
        "GPU Name      :",
        torch.cuda.get_device_name(0)
    )

    memory = (
        torch.cuda.get_device_properties(0).total_memory
        / (1024 ** 3)
    )

    print(
        f"GPU Memory    : {memory:.2f} GB"
    )

else:

    print("WARNING: GPU NOT AVAILABLE")


# ================================================================
# 4. CHECK EXISTING DATA
# ================================================================

print("\n" + "=" * 90)
print("CHECKING EXISTING PREPROCESSED DATA")
print("=" * 90)

required = [
    "X_train",
    "X_test",
    "y_train",
    "y_test"
]

missing = [
    x for x in required
    if x not in globals()
]

if missing:

    raise NameError(
        "Missing variables: "
        + str(missing)
        + "\nRun your previous preprocessing/splitting cells first."
    )


print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)
print("y_train :", y_train.shape)
print("y_test  :", y_test.shape)


# ================================================================
# 5. FEATURES
# ================================================================

if not isinstance(X_train, pd.DataFrame):

    raise TypeError(
        "X_train must be a pandas DataFrame."
    )

if not isinstance(X_test, pd.DataFrame):

    raise TypeError(
        "X_test must be a pandas DataFrame."
    )


FEATURES = list(X_train.columns)

print("\nFeatures used:")

for feature in FEATURES:
    print(" -", feature)


# ================================================================
# 6. LABELS
# ================================================================

train_labels = np.asarray(
    y_train
).astype(int)

test_labels = np.asarray(
    y_test
).astype(int)


print("\nTraining labels :", len(train_labels))
print("Testing labels  :", len(test_labels))

print("\nTraining distribution:")
print(
    pd.Series(train_labels)
    .value_counts()
    .sort_index()
)

print("\nTesting distribution:")
print(
    pd.Series(test_labels)
    .value_counts()
    .sort_index()
)


# ================================================================
# 7. SERIALIZATION
# ================================================================

def clean_value(value):

    if pd.isna(value):
        return "Unknown"

    return str(value)


# ------------------------------------------------
# BASELINE
# ------------------------------------------------

def serialize_baseline(row):

    return "; ".join(
        f"{feature}: {clean_value(row[feature])}"
        for feature in FEATURES
    )


# ------------------------------------------------
# HUMAN READABLE
# ------------------------------------------------

def serialize_human(row):

    return ". ".join(
        f"The patient's {feature} is "
        f"{clean_value(row[feature])}"
        for feature in FEATURES
    ) + "."


# ------------------------------------------------
# KNOWLEDGE
# ------------------------------------------------

KNOWLEDGE = {

    "Genetics":
        "represents hereditary influence related to baldness",

    "Hormonal Changes":
        "represents hormonal factors that may affect hair loss",

    "Medical Conditions":
        "represents health conditions that may affect hair loss",

    "Medications & Treatments":
        "represents treatments or medicines that may influence hair condition",

    "Nutritional Deficiencies":
        "represents lack of nutrients that may affect hair health",

    "Stress":
        "represents psychological or physical stress that may contribute to hair loss",

    "Age":
        "represents the age of the person and may be associated with baldness",

    "Poor Hair Care Habits":
        "represents hair-care behaviors that may affect hair health",

    "Environmental Factors":
        "represents environmental conditions that may affect hair health",

    "Smoking":
        "represents smoking behavior that may negatively affect hair health",

    "Weight Loss":
        "represents weight reduction that may be associated with physiological or nutritional changes"
}


def serialize_knowledge(row):

    parts = []

    for feature in FEATURES:

        value = clean_value(row[feature])

        explanation = KNOWLEDGE.get(
            feature,
            "represents a factor related to hair health"
        )

        parts.append(
            f"{feature} {explanation}. "
            f"The observed value is {value}."
        )

    return " ".join(parts)


# ------------------------------------------------
# HUMAN + KNOWLEDGE
# ------------------------------------------------

def serialize_human_knowledge(row):

    return (
        serialize_human(row)
        + " "
        + serialize_knowledge(row)
    )


# ------------------------------------------------
# NUMERIC KNOWLEDGE
# ------------------------------------------------

def serialize_numeric_knowledge(row):

    parts = []

    for feature in FEATURES:

        value = clean_value(row[feature])

        if feature.lower() == "age":

            parts.append(
                f"Age is a numerical demographic feature. "
                f"The observed age value is {value}."
            )

        else:

            explanation = KNOWLEDGE.get(
                feature,
                "represents a factor related to hair health"
            )

            parts.append(
                f"{feature} {explanation}. "
                f"The observed value is {value}."
            )

    return " ".join(parts)


# ------------------------------------------------
# TERSE
# ------------------------------------------------

def serialize_terse(row):

    return " | ".join(
        f"{feature}={clean_value(row[feature])}"
        for feature in FEATURES
    )


# ================================================================
# 8. EXAMPLE
# ================================================================

print("\n" + "=" * 90)
print("SERIALIZATION EXAMPLE")
print("=" * 90)

example = X_train.iloc[0]

print("\nBASELINE:")
print(serialize_baseline(example))

print("\nHUMAN:")
print(serialize_human(example))

print("\nKNOWLEDGE:")
print(serialize_knowledge(example))

print("\nHUMAN + KNOWLEDGE:")
print(serialize_human_knowledge(example))

print("\nNUMERIC KNOWLEDGE:")
print(serialize_numeric_knowledge(example))

print("\nTERSE:")
print(serialize_terse(example))


# ================================================================
# 9. SIX QWEN EXPERIMENTS
# ================================================================

QWEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

qwen_experiments = [

    {
        "id": "LLM 1",
        "name": "Qwen Baseline",
        "serialization": serialize_baseline
    },

    {
        "id": "LLM 2",
        "name": "Qwen + Human-Readable Serialization",
        "serialization": serialize_human
    },

    {
        "id": "LLM 3",
        "name": "Qwen + Feature Knowledge Augmentation",
        "serialization": serialize_knowledge
    },

    {
        "id": "LLM 4",
        "name": "Qwen + Human-Readable + Knowledge",
        "serialization": serialize_human_knowledge
    },

    {
        "id": "LLM 5",
        "name": "Qwen + Numeric Feature Knowledge",
        "serialization": serialize_numeric_knowledge
    },

    {
        "id": "LLM 6",
        "name": "Qwen + Standard Terse Serialization",
        "serialization": serialize_terse
    }
]


# ================================================================
# 10. DATASET CLASS
# ================================================================

class TextClassificationDataset(Dataset):

    def __init__(
        self,
        texts,
        labels,
        tokenizer,
        max_length=256
    ):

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

            "input_ids":
                encoding["input_ids"].squeeze(0),

            "attention_mask":
                encoding["attention_mask"].squeeze(0),

            "labels":
                torch.tensor(
                    self.labels[index],
                    dtype=torch.long
                )
        }


# ================================================================
# 11. FIXED LORA
# ================================================================

LORA_CONFIG = LoraConfig(

    task_type=TaskType.SEQ_CLS,

    r=8,

    lora_alpha=16,

    lora_dropout=0.05,

    target_modules=[
        "q_proj",
        "v_proj"
    ],

    # IMPORTANT:
    # Train the classification score layer too.
    modules_to_save=[
        "score"
    ],

    bias="none"
)


# ================================================================
# 12. TRAIN + EVALUATE
# ================================================================

def train_qwen(
    train_texts,
    test_texts,
    train_labels,
    test_labels
):

    print("\nLoading Qwen tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        QWEN_MODEL,
        use_fast=True
    )


    # ------------------------------------------------
    # PAD TOKEN
    # ------------------------------------------------

    if tokenizer.pad_token is None:

        tokenizer.pad_token = tokenizer.eos_token


    # ------------------------------------------------
    # DATASET
    # ------------------------------------------------

    train_dataset = TextClassificationDataset(
        train_texts,
        train_labels,
        tokenizer,
        max_length=256
    )

    test_dataset = TextClassificationDataset(
        test_texts,
        test_labels,
        tokenizer,
        max_length=256
    )


    # ------------------------------------------------
    # DATALOADER
    # ------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0
    )


    # ------------------------------------------------
    # MODEL - FP32
    # ------------------------------------------------

    print("Loading Qwen model in FP32...")

    model = AutoModelForSequenceClassification.from_pretrained(
        QWEN_MODEL,
        num_labels=2,
        torch_dtype=torch.float32
    )


    model.config.pad_token_id = (
        tokenizer.pad_token_id
    )


    # ------------------------------------------------
    # APPLY LORA
    # ------------------------------------------------

    print("Applying LoRA...")

    model = get_peft_model(
        model,
        LORA_CONFIG
    )

    model.print_trainable_parameters()


    # ------------------------------------------------
    # GPU
    # ------------------------------------------------

    model.to(device)


    # ------------------------------------------------
    # OPTIMIZER
    # ------------------------------------------------

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=5e-5
    )


    # ------------------------------------------------
    # TRAIN
    # ------------------------------------------------

    model.train()

    total_loss = 0.0

    for batch_number, batch in enumerate(
        train_loader
    ):

        input_ids = batch[
            "input_ids"
        ].to(device)

        attention_mask = batch[
            "attention_mask"
        ].to(device)

        labels = batch[
            "labels"
        ].to(device)


        optimizer.zero_grad(
            set_to_none=True
        )


        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )


        loss = outputs.loss

        loss.backward()

        optimizer.step()

        total_loss += loss.item()


        if (
            (batch_number + 1) % 250 == 0
        ):

            print(
                f"Batch {batch_number + 1}/"
                f"{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )


    print(
        f"Average Loss: "
        f"{total_loss / len(train_loader):.4f}"
    )


    # ------------------------------------------------
    # EVALUATION
    # ------------------------------------------------

    print("Evaluating...")

    model.eval()

    predictions = []
    true_labels = []


    with torch.no_grad():

        for batch in test_loader:

            input_ids = batch[
                "input_ids"
            ].to(device)

            attention_mask = batch[
                "attention_mask"
            ].to(device)


            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )


            pred = torch.argmax(
                outputs.logits,
                dim=1
            )


            predictions.extend(
                pred.cpu().numpy().tolist()
            )

            true_labels.extend(
                batch["labels"]
                .numpy()
                .tolist()
            )


    # ------------------------------------------------
    # METRICS
    # ------------------------------------------------

    accuracy = accuracy_score(
        true_labels,
        predictions
    )

    precision = precision_score(
        true_labels,
        predictions,
        average="binary",
        zero_division=0
    )

    recall = recall_score(
        true_labels,
        predictions,
        average="binary",
        zero_division=0
    )

    f1 = f1_score(
        true_labels,
        predictions,
        average="binary",
        zero_division=0
    )


    print("\nRESULT")

    print(
        f"Accuracy : {accuracy * 100:.2f}%"
    )

    print(
        f"Precision: {precision * 100:.2f}%"
    )

    print(
        f"Recall   : {recall * 100:.2f}%"
    )

    print(
        f"F1-score : {f1 * 100:.2f}%"
    )


    # ------------------------------------------------
    # CLEAN GPU
    # ------------------------------------------------

    del model
    del tokenizer
    del train_dataset
    del test_dataset
    del train_loader
    del test_loader
    del optimizer

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

        torch.cuda.ipc_collect()


    return (
        accuracy,
        precision,
        recall,
        f1
    )


# ================================================================
# 13. RUN SIX QWEN MODELS
# ================================================================

qwen_results = []


for experiment in qwen_experiments:

    print("\n\n")
    print("=" * 90)
    print(
        experiment["id"],
        ":",
        experiment["name"]
    )
    print("=" * 90)

    try:

        print("\nCreating serialized text...")

        train_texts = [
            experiment["serialization"](row)
            for _, row in X_train.iterrows()
        ]

        test_texts = [
            experiment["serialization"](row)
            for _, row in X_test.iterrows()
        ]


        (
            accuracy,
            precision,
            recall,
            f1
        ) = train_qwen(

            train_texts,
            test_texts,
            train_labels,
            test_labels
        )


        qwen_results.append({

            "Model ID":
                experiment["id"],

            "Model Name":
                experiment["name"],

            "Base LLM":
                QWEN_MODEL,

            "Accuracy":
                accuracy,

            "Precision":
                precision,

            "Recall":
                recall,

            "F1-score":
                f1

        })


        # Free text memory
        del train_texts
        del test_texts

        gc.collect()


        # ------------------------------------------------
        # SAVE AFTER EVERY MODEL
        # ------------------------------------------------

        qwen_df = pd.DataFrame(
            qwen_results
        )

        qwen_df.to_excel(
            "/content/Qwen_6_LLM_Results.xlsx",
            index=False
        )


    except Exception as error:

        print("\nMODEL FAILED")
        print(
            "Error:",
            repr(error)
        )


        qwen_results.append({

            "Model ID":
                experiment["id"],

            "Model Name":
                experiment["name"],

            "Base LLM":
                QWEN_MODEL,

            "Accuracy":
                "FAILED",

            "Precision":
                "FAILED",

            "Recall":
                "FAILED",

            "F1-score":
                "FAILED"

        })


        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

            torch.cuda.ipc_collect()


# ================================================================
# 14. QWEN FINAL TABLE
# ================================================================

qwen_results_df = pd.DataFrame(
    qwen_results
)


print("\n\n")
print("=" * 110)
print("FINAL 6 QWEN RESULTS")
print("=" * 110)


qwen_display = qwen_results_df.copy()


for column in [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score"
]:

    qwen_display[column] = qwen_display[
        column
    ].apply(

        lambda x:
        f"{x * 100:.2f}%"
        if isinstance(x, (float, np.floating))
        else x

    )


display(qwen_display)


print("\nSaved to:")
print("/content/Qwen_6_LLM_Results.xlsx")

print("\n")
print("=" * 90)
print("CELL 1 COMPLETED - ALL 6 QWEN MODELS")
print("=" * 90)
