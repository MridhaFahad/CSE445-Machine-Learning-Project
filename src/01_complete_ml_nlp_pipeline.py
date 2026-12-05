# Source notebook: Baldness_Complete_ML_NLP_Best_Version.ipynb
# Project: From Tabular Data to Text: Comparing Machine Learning, BERT, and Lightweight LLMs for Baldness Prediction
# Generated companion script. Run in a compatible notebook/Colab environment.
# Notebook magics/shell commands are retained as comments; see the .ipynb for execution.

# ----------------------------------------------------------------------------
# # Baldness Classification — Complete ML + NLP Notebook
# 
# This notebook keeps the original ML and NLP workflow but corrects the main methodological issue in the ML section:
# 
# - the train/test split is performed **before** preprocessing;
# - imputation, encoding, and scaling are placed **inside a scikit-learn Pipeline**;
# - hyperparameter tuning is performed only on the training set with **StratifiedKFold**;
# - the test set remains untouched until final evaluation;
# - all five tuning methods use the same parameter **bounds/types**;
# - GridSearchCV uses a deliberately small discretized grid because grid search requires explicit candidate values;
# - CV scores and final test metrics are both reported;
# - failed model/method combinations are recorded rather than silently disappearing.
# 
# The NLP/LLM section from the supplied notebook is retained after the corrected ML section.


# %% Cell 2
# ============================================================
# 1. INSTALL REQUIRED PACKAGES
# ============================================================

# NOTEBOOK COMMAND: !pip -q install -U scikit-optimize hyperopt optuna lightgbm catboost xgboost


# %% Cell 3
# ============================================================
# 2. IMPORTS
# ============================================================

import os
import gc
import random
import warnings
import numpy as np
import pandas as pd

from IPython.display import display

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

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

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from scipy.stats import uniform as sp_uniform
from scipy.stats import randint as sp_randint
from scipy.stats import loguniform as sp_loguniform

from skopt import BayesSearchCV
from skopt.space import Categorical, Integer, Real

import optuna
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

print("Imports completed.")


# %% Cell 4
# ============================================================
# 3. LOAD DATA
# ============================================================

DATA_PATH = "baldness_dataset.csv"

df = pd.read_csv(DATA_PATH)

if "Id" in df.columns:
    df = df.drop(columns=["Id"])

if "Baldness" not in df.columns:
    raise ValueError("Target column 'Baldness' was not found.")

print("Dataset shape:", df.shape)
display(df.head())


# %% Cell 5
# ============================================================
# 4. DEFINE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["Baldness"]).copy()
y = df["Baldness"].copy()

print("Feature shape:", X.shape)
print("Target shape :", y.shape)

print("\nTarget distribution:")
print(y.value_counts(dropna=False).sort_index())


# %% Cell 6
# ============================================================
# 5. DATA QUALITY CHECK
# ============================================================

print("Missing values by column:")
display(df.isnull().sum().to_frame("Missing"))

print("\nDuplicate rows:", df.duplicated().sum())
print("\nFeature dtypes:")
display(X.dtypes.to_frame("dtype"))


# %% Cell 7
# ============================================================
# 6. TRAIN / TEST SPLIT
# ============================================================
# IMPORTANT:
# Do NOT impute, scale, or encode the complete dataset before this
# split. The test set must remain completely unseen during tuning.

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

print("\nTraining class distribution:")
print(y_train.value_counts(normalize=True).sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts(normalize=True).sort_index())


# %% Cell 8
# ============================================================
# 7. BUILD LEAKAGE-SAFE PREPROCESSOR
# ============================================================
# Every imputer/encoder/scaler is fitted only inside each CV training
# fold when used through the Pipeline.

numeric_features = X_train.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

categorical_features = [
    col for col in X_train.columns
    if col not in numeric_features
]

print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ],
    remainder="drop"
)

print("Leakage-safe preprocessing pipeline created.")


# %% Cell 9
# ============================================================
# 8. BASELINE MODELS — 17 MODELS
# ============================================================

GPU_AVAILABLE = False

try:
    import torch
    GPU_AVAILABLE = torch.cuda.is_available()
except Exception:
    GPU_AVAILABLE = False

print("GPU available:", GPU_AVAILABLE)

CATBOOST_TASK = "GPU" if GPU_AVAILABLE else "CPU"
XGB_DEVICE = "cuda" if GPU_AVAILABLE else "cpu"

stacking_estimators = [
    (
        "lr",
        LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        )
    ),
    (
        "dt",
        DecisionTreeClassifier(
            random_state=RANDOM_STATE
        )
    )
]

voting_estimators = [
    (
        "lr",
        LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        )
    ),
    (
        "dt",
        DecisionTreeClassifier(
            random_state=RANDOM_STATE
        )
    )
]

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ),

    "Decision Tree":
        DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),

    "Random Forest":
        RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

    "AdaBoost":
        AdaBoostClassifier(
            random_state=RANDOM_STATE
        ),

    "Gradient Boosting":
        GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),

    "SVM":
        SVC(
            probability=True,
            random_state=RANDOM_STATE
        ),

    "KNN":
        KNeighborsClassifier(
            n_jobs=1
        ),

    "Naive Bayes":
        GaussianNB(),

    "Bagging Classifier":
        BaggingClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

    "Stacking Classifier":
        StackingClassifier(
            estimators=stacking_estimators,
            final_estimator=LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE
            ),
            n_jobs=1
        ),

    "Voting Classifier":
        VotingClassifier(
            estimators=voting_estimators,
            voting="soft",
            n_jobs=1
        ),

    "CatBoost":
        CatBoostClassifier(
            verbose=0,
            random_seed=RANDOM_STATE,
            task_type=CATBOOST_TASK,
            allow_writing_files=False
        ),

    "XGBoost":
        XGBClassifier(
            tree_method="hist",
            device=XGB_DEVICE,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

    "LightGBM":
        LGBMClassifier(
            verbose=-1,
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

    "Extra Trees":
        ExtraTreesClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

    "HistGradientBoosting":
        HistGradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),

    "Ridge Classifier":
        RidgeClassifier(
            random_state=RANDOM_STATE
        )
}

print("Number of baseline models:", len(models))


# %% Cell 10
# ============================================================
# 9. BASELINE EVALUATION
# ============================================================

def make_pipeline(model):
    return Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("model", clone(model))
        ]
    )


def get_score_for_auc(fitted_pipeline, X_eval, y_pred):
    model = fitted_pipeline.named_steps["model"]

    if hasattr(fitted_pipeline, "predict_proba"):
        try:
            return fitted_pipeline.predict_proba(X_eval)[:, 1]
        except Exception:
            pass

    if hasattr(model, "decision_function"):
        try:
            return fitted_pipeline.decision_function(X_eval)
        except Exception:
            pass

    return y_pred


baseline_results = []

print("=" * 100)
print("TRAINING 17 BASELINE MODELS")
print("=" * 100)

for name, model in models.items():

    print(f"Training: {name}")

    pipeline = make_pipeline(model)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_score = get_score_for_auc(
        pipeline,
        X_test,
        y_pred
    )

    baseline_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred) * 100,
        "Precision": precision_score(
            y_test, y_pred,
            average="weighted",
            zero_division=0
        ) * 100,
        "Recall": recall_score(
            y_test, y_pred,
            average="weighted",
            zero_division=0
        ) * 100,
        "F1-Score": f1_score(
            y_test, y_pred,
            average="weighted",
            zero_division=0
        ) * 100,
        "AUC": roc_auc_score(y_test, y_score)
    })

baseline_results_df = (
    pd.DataFrame(baseline_results)
    .sort_values("Accuracy", ascending=False)
    .reset_index(drop=True)
)

display(baseline_results_df)

baseline_results_df.to_excel(
    "ML_Baseline_Results.xlsx",
    index=False
)

print("\nSaved: ML_Baseline_Results.xlsx")

# ----------------------------------------------------------------------------
# ## Hyperparameter tuning methodology
# 
# The tuning section below follows this protocol:
# 
# 1. The test set is never used during hyperparameter optimization.
# 2. The training set is evaluated with the same 3-fold `StratifiedKFold` split for every method.
# 3. Preprocessing is part of the estimator pipeline, so each CV fold learns its own imputation/encoding/scaling parameters.
# 4. RandomizedSearchCV, Hyperopt, BayesSearchCV, and Optuna sample continuous/integer/categorical parameter bounds.
# 5. GridSearchCV uses a small explicit grid derived from the same bounds; it cannot search a continuous interval directly.
# 6. The selected model is refit on the complete training set and evaluated once on the untouched test set.
# 7. The reported CV score should be used when comparing tuning methods; do not choose a tuning method based on test-set performance and then claim the test set was independent.


# %% Cell 12
# ============================================================
# 10. HYPERPARAMETER TUNING — 17 MODELS x 5 METHODS
# ============================================================

CV_FOLDS = 3

# Increase these if you have enough compute.
# 20 is a practical starting point for 17 models x 5 methods.
N_RANDOM = 20
N_BAYES = 20
N_OPTUNA = 20
N_HYPEROPT = 20

SCORING = "accuracy"

cv_splitter = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

# ------------------------------------------------------------
# One shared parameter specification per model.
#
# ("cat", choices)
# ("int", low, high)
# ("float", low, high)
# ("float-log", low, high)
# ------------------------------------------------------------

model_specs = {

    "Logistic Regression": {
        "model": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ),
        "params": {
            "C": ("float-log", 0.001, 100.0)
        }
    },

    "Decision Tree": {
        "model": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        "params": {
            "max_depth": ("int", 2, 30),
            "min_samples_split": ("int", 2, 20),
            "min_samples_leaf": ("int", 1, 10)
        }
    },

    "Random Forest": {
        "model": RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        "params": {
            "n_estimators": ("int", 50, 300),
            "max_depth": ("int", 3, 30),
            "min_samples_split": ("int", 2, 20),
            "min_samples_leaf": ("int", 1, 10),
            "max_features": ("cat", ["sqrt", "log2", None])
        }
    },

    "AdaBoost": {
        "model": AdaBoostClassifier(
            random_state=RANDOM_STATE
        ),
        "params": {
            "n_estimators": ("int", 30, 200),
            "learning_rate": ("float-log", 0.01, 2.0)
        }
    },

    "Gradient Boosting": {
        "model": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
        "params": {
            "n_estimators": ("int", 50, 300),
            "learning_rate": ("float-log", 0.01, 0.3),
            "max_depth": ("int", 2, 8),
            "min_samples_split": ("int", 2, 20)
        }
    },

    "SVM": {
        "model": SVC(
            probability=True,
            random_state=RANDOM_STATE
        ),
        "params": {
            "C": ("float-log", 0.01, 100.0),
            "kernel": ("cat", ["linear", "rbf"]),
            "gamma": ("float-log", 1e-4, 1.0)
        }
    },

    "KNN": {
        "model": KNeighborsClassifier(
            n_jobs=1
        ),
        "params": {
            "n_neighbors": ("int", 3, 25),
            "weights": ("cat", ["uniform", "distance"]),
            "p": ("int", 1, 2)
        }
    },

    "Naive Bayes": {
        "model": GaussianNB(),
        "params": {
            "var_smoothing": ("float-log", 1e-10, 1e-6)
        }
    },

    "Bagging Classifier": {
        "model": BaggingClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        "params": {
            "n_estimators": ("int", 10, 150),
            "max_samples": ("float", 0.3, 1.0),
            "max_features": ("float", 0.3, 1.0)
        }
    },

    "Stacking Classifier": {
        "model": StackingClassifier(
            estimators=[
                (
                    "lr",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=RANDOM_STATE
                    )
                ),
                (
                    "dt",
                    DecisionTreeClassifier(
                        random_state=RANDOM_STATE
                    )
                )
            ],
            final_estimator=LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE
            ),
            n_jobs=1
        ),
        "params": {
            "final_estimator__C": ("float-log", 0.01, 100.0)
        }
    },

    "Voting Classifier": {
        "model": VotingClassifier(
            estimators=[
                (
                    "lr",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=RANDOM_STATE
                    )
                ),
                (
                    "dt",
                    DecisionTreeClassifier(
                        random_state=RANDOM_STATE
                    )
                )
            ],
            voting="soft",
            n_jobs=1
        ),
        "params": {
            "lr__C": ("float-log", 0.01, 100.0),
            "dt__max_depth": ("int", 2, 30)
        }
    },

    "CatBoost": {
        "model": CatBoostClassifier(
            verbose=0,
            random_seed=RANDOM_STATE,
            task_type=CATBOOST_TASK,
            allow_writing_files=False
        ),
        "params": {
            "depth": ("int", 3, 10),
            "iterations": ("int", 50, 300),
            "learning_rate": ("float-log", 0.01, 0.3),
            "l2_leaf_reg": ("float-log", 1.0, 20.0)
        }
    },

    "XGBoost": {
        "model": XGBClassifier(
            tree_method="hist",
            device=XGB_DEVICE,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        "params": {
            "n_estimators": ("int", 50, 300),
            "max_depth": ("int", 2, 10),
            "learning_rate": ("float-log", 0.01, 0.3),
            "subsample": ("float", 0.6, 1.0)
        }
    },

    "LightGBM": {
        "model": LGBMClassifier(
            verbose=-1,
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        "params": {
            "n_estimators": ("int", 50, 300),
            "learning_rate": ("float-log", 0.01, 0.3),
            "num_leaves": ("int", 15, 127),
            "min_child_samples": ("int", 5, 50)
        }
    },

    "Extra Trees": {
        "model": ExtraTreesClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        "params": {
            "n_estimators": ("int", 50, 300),
            "max_depth": ("int", 3, 30),
            "min_samples_split": ("int", 2, 20),
            "min_samples_leaf": ("int", 1, 10)
        }
    },

    "HistGradientBoosting": {
        "model": HistGradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
        "params": {
            "max_iter": ("int", 50, 300),
            "learning_rate": ("float-log", 0.01, 0.3),
            "max_leaf_nodes": ("int", 15, 127),
            "min_samples_leaf": ("int", 10, 50)
        }
    },

    "Ridge Classifier": {
        "model": RidgeClassifier(
            random_state=RANDOM_STATE
        ),
        "params": {
            "alpha": ("float-log", 0.01, 100.0)
        }
    }
}

print("Models in tuning:", len(model_specs))
print("Expected model/method combinations:", len(model_specs) * 5)


# %% Cell 13
# ============================================================
# 11. SEARCH-SPACE ADAPTERS
# ============================================================

def spec_to_grid(spec, n_points=3):
    kind = spec[0]

    if kind == "cat":
        return list(spec[1])

    if kind == "int":
        lo, hi = spec[1], spec[2]
        values = np.linspace(lo, hi, n_points).round().astype(int)
        return sorted(set(values.tolist()))

    if kind == "float":
        lo, hi = spec[1], spec[2]
        return np.linspace(lo, hi, n_points).tolist()

    if kind == "float-log":
        lo, hi = spec[1], spec[2]
        return np.logspace(
            np.log10(lo),
            np.log10(hi),
            n_points
        ).tolist()

    raise ValueError(f"Unknown spec type: {kind}")


def spec_to_random_dist(spec):
    kind = spec[0]

    if kind == "cat":
        return list(spec[1])

    if kind == "int":
        return sp_randint(spec[1], spec[2] + 1)

    if kind == "float":
        return sp_uniform(spec[1], spec[2] - spec[1])

    if kind == "float-log":
        return sp_loguniform(spec[1], spec[2])

    raise ValueError(f"Unknown spec type: {kind}")


def spec_to_bayes(spec):
    kind = spec[0]

    if kind == "cat":
        return Categorical(list(spec[1]))

    if kind == "int":
        return Integer(spec[1], spec[2])

    if kind == "float":
        return Real(spec[1], spec[2])

    if kind == "float-log":
        return Real(
            spec[1],
            spec[2],
            prior="log-uniform"
        )

    raise ValueError(f"Unknown spec type: {kind}")


def spec_to_hyperopt(name, spec):
    kind = spec[0]

    if kind == "cat":
        return hp.choice(name, list(spec[1]))

    if kind == "int":
        return hp.quniform(
            name,
            spec[1],
            spec[2],
            1
        )

    if kind == "float":
        return hp.uniform(
            name,
            spec[1],
            spec[2]
        )

    if kind == "float-log":
        return hp.loguniform(
            name,
            np.log(spec[1]),
            np.log(spec[2])
        )

    raise ValueError(f"Unknown spec type: {kind}")


def optuna_suggest(trial, name, spec):
    kind = spec[0]

    if kind == "cat":
        return trial.suggest_categorical(
            name,
            list(spec[1])
        )

    if kind == "int":
        return trial.suggest_int(
            name,
            spec[1],
            spec[2]
        )

    if kind == "float":
        return trial.suggest_float(
            name,
            spec[1],
            spec[2]
        )

    if kind == "float-log":
        return trial.suggest_float(
            name,
            spec[1],
            spec[2],
            log=True
        )

    raise ValueError(f"Unknown spec type: {kind}")


def clean_params(params, param_specs):
    cleaned = {}

    for name, value in params.items():

        kind = param_specs[name][0]

        if kind == "int":
            cleaned[name] = int(round(float(value)))
        else:
            cleaned[name] = value

    return cleaned


def make_tuning_pipeline(model):
    return Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("model", clone(model))
        ]
    )


def prefix_model_params(params):
    return {
        f"model__{name}": value
        for name, value in params.items()
    }


def unprefix_model_params(params):
    return {
        name.replace("model__", "", 1): value
        for name, value in params.items()
        if name.startswith("model__")
    }


print("Search-space adapters ready.")


# %% Cell 14
# ============================================================
# 12. FINAL TEST EVALUATION FUNCTION
# ============================================================

def evaluate_final_model(
    model_name,
    method_name,
    fitted_pipeline,
    best_cv_accuracy,
    best_params=None,
    error=None
):

    if error is not None:
        return {
            "Model": model_name,
            "Hyper-tuning Method": method_name,
            "Best CV Accuracy": np.nan,
            "Test Accuracy": np.nan,
            "Test Precision": np.nan,
            "Test Recall": np.nan,
            "Test F1-Score": np.nan,
            "Best Parameters": None,
            "Status": "FAILED",
            "Error": str(error)[:500]
        }

    y_pred = fitted_pipeline.predict(X_test)

    return {
        "Model": model_name,
        "Hyper-tuning Method": method_name,
        "Best CV Accuracy": best_cv_accuracy * 100,
        "Test Accuracy": accuracy_score(
            y_test,
            y_pred
        ) * 100,
        "Test Precision": precision_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        ) * 100,
        "Test Recall": recall_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        ) * 100,
        "Test F1-Score": f1_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        ) * 100,
        "Best Parameters": best_params,
        "Status": "SUCCESS",
        "Error": ""
    }


# ============================================================
# 13. RUN ALL FIVE TUNING METHODS
# ============================================================

tuning_results = []
best_estimators = {}

method_order = [
    "RandomizedSearchCV",
    "GridSearchCV",
    "Hyperopt",
    "BayesSearchCV",
    "Optuna"
]

for model_name, config in model_specs.items():

    base_model = config["model"]
    param_specs = config["params"]

    print("\n" + "=" * 100)
    print(f"MODEL: {model_name}")
    print("=" * 100)

    # All search parameters must refer to the model step.
    model_param_specs = {
        f"model__{name}": spec
        for name, spec in param_specs.items()
    }

    # --------------------------------------------------------
    # 1. RandomizedSearchCV
    # --------------------------------------------------------

    try:
        print("[1/5] RandomizedSearchCV...", end=" ")

        random_dist = {
            name: spec_to_random_dist(spec)
            for name, spec in model_param_specs.items()
        }

        search = RandomizedSearchCV(
            estimator=make_tuning_pipeline(base_model),
            param_distributions=random_dist,
            n_iter=N_RANDOM,
            cv=cv_splitter,
            scoring=SCORING,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True,
            error_score="raise"
        )

        search.fit(X_train, y_train)

        result = evaluate_final_model(
            model_name,
            "RandomizedSearchCV",
            search.best_estimator_,
            search.best_score_,
            unprefix_model_params(search.best_params_)
        )

        tuning_results.append(result)
        best_estimators[(model_name, "RandomizedSearchCV")] = search.best_estimator_

        print("DONE")

    except Exception as e:
        print("FAILED")
        tuning_results.append(
            evaluate_final_model(
                model_name,
                "RandomizedSearchCV",
                None,
                np.nan,
                error=e
            )
        )

    # --------------------------------------------------------
    # 2. GridSearchCV
    # --------------------------------------------------------

    try:
        print("[2/5] GridSearchCV...", end=" ")

        grid_params = {
            name: spec_to_grid(spec, n_points=3)
            for name, spec in model_param_specs.items()
        }

        search = GridSearchCV(
            estimator=make_tuning_pipeline(base_model),
            param_grid=grid_params,
            cv=cv_splitter,
            scoring=SCORING,
            n_jobs=1,
            refit=True,
            error_score="raise"
        )

        search.fit(X_train, y_train)

        result = evaluate_final_model(
            model_name,
            "GridSearchCV",
            search.best_estimator_,
            search.best_score_,
            unprefix_model_params(search.best_params_)
        )

        tuning_results.append(result)
        best_estimators[(model_name, "GridSearchCV")] = search.best_estimator_

        print("DONE")

    except Exception as e:
        print("FAILED")
        tuning_results.append(
            evaluate_final_model(
                model_name,
                "GridSearchCV",
                None,
                np.nan,
                error=e
            )
        )

    # --------------------------------------------------------
    # 3. Hyperopt
    # --------------------------------------------------------

    try:
        print("[3/5] Hyperopt...", end=" ")

        hyperopt_space = {
            name: spec_to_hyperopt(name, spec)
            for name, spec in model_param_specs.items()
        }

        def hyperopt_objective(
            params,
            _base_model=base_model,
            _param_specs=model_param_specs
        ):

            params = clean_params(
                params,
                _param_specs
            )

            model = clone(_base_model)
            model.set_params(**unprefix_model_params(params))

            pipeline = make_tuning_pipeline(model)

            score = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=cv_splitter,
                scoring=SCORING,
                n_jobs=1
            ).mean()

            return {
                "loss": -score,
                "status": STATUS_OK
            }

        trials = Trials()

        raw_best = fmin(
            fn=hyperopt_objective,
            space=hyperopt_space,
            algo=tpe.suggest,
            max_evals=N_HYPEROPT,
            trials=trials,
            rstate=np.random.default_rng(RANDOM_STATE),
            show_progressbar=False
        )

        # hp.choice returns an index.
        best_params_prefixed = {}

        for name, spec in model_param_specs.items():

            if spec[0] == "cat":
                best_params_prefixed[name] = (
                    spec[1][raw_best[name]]
                )
            else:
                best_params_prefixed[name] = raw_best[name]

        best_params_prefixed = clean_params(
            best_params_prefixed,
            model_param_specs
        )

        best_params = unprefix_model_params(
            best_params_prefixed
        )

        model = clone(base_model)
        model.set_params(**best_params)

        pipeline = make_tuning_pipeline(model)

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv_splitter,
            scoring=SCORING,
            n_jobs=1
        )

        best_cv = cv_scores.mean()

        pipeline.fit(X_train, y_train)

        result = evaluate_final_model(
            model_name,
            "Hyperopt",
            pipeline,
            best_cv,
            best_params
        )

        tuning_results.append(result)
        best_estimators[(model_name, "Hyperopt")] = pipeline

        print("DONE")

    except Exception as e:
        print("FAILED")
        tuning_results.append(
            evaluate_final_model(
                model_name,
                "Hyperopt",
                None,
                np.nan,
                error=e
            )
        )

    # --------------------------------------------------------
    # 4. BayesSearchCV
    # --------------------------------------------------------

    try:
        print("[4/5] BayesSearchCV...", end=" ")

        bayes_space = {
            name: spec_to_bayes(spec)
            for name, spec in model_param_specs.items()
        }

        search = BayesSearchCV(
            estimator=make_tuning_pipeline(base_model),
            search_spaces=bayes_space,
            n_iter=N_BAYES,
            cv=cv_splitter,
            scoring=SCORING,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True
        )

        search.fit(X_train, y_train)

        result = evaluate_final_model(
            model_name,
            "BayesSearchCV",
            search.best_estimator_,
            search.best_score_,
            unprefix_model_params(search.best_params_)
        )

        tuning_results.append(result)
        best_estimators[(model_name, "BayesSearchCV")] = search.best_estimator_

        print("DONE")

    except Exception as e:
        print("FAILED")
        tuning_results.append(
            evaluate_final_model(
                model_name,
                "BayesSearchCV",
                None,
                np.nan,
                error=e
            )
        )

    # --------------------------------------------------------
    # 5. Optuna
    # --------------------------------------------------------

    try:
        print("[5/5] Optuna...", end=" ")

        def optuna_objective(
            trial,
            _base_model=base_model,
            _param_specs=param_specs
        ):

            params = {
                name: optuna_suggest(
                    trial,
                    name,
                    spec
                )
                for name, spec in _param_specs.items()
            }

            model = clone(_base_model)
            model.set_params(**params)

            pipeline = make_tuning_pipeline(model)

            score = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=cv_splitter,
                scoring=SCORING,
                n_jobs=1
            ).mean()

            return score

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=RANDOM_STATE
            )
        )

        study.optimize(
            optuna_objective,
            n_trials=N_OPTUNA,
            show_progress_bar=False
        )

        best_params = study.best_params

        model = clone(base_model)
        model.set_params(**best_params)

        pipeline = make_tuning_pipeline(model)

        pipeline.fit(X_train, y_train)

        result = evaluate_final_model(
            model_name,
            "Optuna",
            pipeline,
            study.best_value,
            best_params
        )

        tuning_results.append(result)
        best_estimators[(model_name, "Optuna")] = pipeline

        print("DONE")

    except Exception as e:
        print("FAILED")
        tuning_results.append(
            evaluate_final_model(
                model_name,
                "Optuna",
                None,
                np.nan,
                error=e
            )
        )

    gc.collect()


# ============================================================
# 14. FINAL TUNING RESULT TABLE
# ============================================================

tuning_results_df = pd.DataFrame(tuning_results)

tuning_results_df["Hyper-tuning Method"] = pd.Categorical(
    tuning_results_df["Hyper-tuning Method"],
    categories=method_order,
    ordered=True
)

tuning_results_df = (
    tuning_results_df
    .sort_values(
        ["Model", "Hyper-tuning Method"]
    )
    .reset_index(drop=True)
)

print("=" * 120)
print("HYPERPARAMETER TUNING RESULTS")
print("=" * 120)

display(
    tuning_results_df[
        [
            "Model",
            "Hyper-tuning Method",
            "Best CV Accuracy",
            "Test Accuracy",
            "Test Precision",
            "Test Recall",
            "Test F1-Score",
            "Status"
        ]
    ]
)

successful = (
    tuning_results_df["Status"] == "SUCCESS"
).sum()

print("\nSuccessful results:", successful)
print("Expected results  :", 17 * 5)

if successful == 17 * 5:
    print("STATUS: ALL 85 MODEL/METHOD RESULTS COMPLETED.")
else:
    print(
        "WARNING:",
        17 * 5 - successful,
        "model/method combinations failed."
    )

tuning_results_df.to_excel(
    "Table_2_Hyperparameter_Tuning_Results.xlsx",
    index=False
)

print("\nSaved: Table_2_Hyperparameter_Tuning_Results.xlsx")


# %% Cell 15
# ============================================================
# 15. BEST CV RESULT PER MODEL
# ============================================================

successful_results = tuning_results_df[
    tuning_results_df["Status"] == "SUCCESS"
].copy()

best_method_per_model = (
    successful_results
    .sort_values(
        ["Model", "Best CV Accuracy"],
        ascending=[True, False]
    )
    .groupby("Model", as_index=False)
    .first()
)

print("Best tuning method according to TRAINING CV performance:")
display(
    best_method_per_model[
        [
            "Model",
            "Hyper-tuning Method",
            "Best CV Accuracy",
            "Test Accuracy",
            "Test Precision",
            "Test Recall",
            "Test F1-Score"
        ]
    ]
)

best_method_per_model.to_excel(
    "Best_Tuning_Method_Per_Model.xlsx",
    index=False
)

print("\nImportant: use CV performance to select the tuning method.")
print("The test set is reserved for final unbiased evaluation.")


# %% Cell 16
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


# %% Cell 17
# Download results as Excel (.xlsx)

results_df.to_excel(
    "NLP_Baseline_Results.xlsx",
    index=False
)

from google.colab import files

files.download("NLP_Baseline_Results.xlsx")


# %% Cell 18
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


# %% Cell 19
# ================================================================
# FIX COLAB ENVIRONMENT
# Run this cell ONCE before running the 8 LLM experiment
# ================================================================

# NOTEBOOK COMMAND: !pip uninstall -y torchao -q
# NOTEBOOK COMMAND: !pip install -U torchao -q

print("torchao installation completed.")
print("IMPORTANT: Restart the Colab runtime now.")


# %% Cell 20
fp16=True
bf16=False


# %% Cell 21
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


# %% Cell 22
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


# %% Cell 23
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
