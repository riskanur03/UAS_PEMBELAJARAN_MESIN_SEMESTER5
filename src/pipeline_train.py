from pathlib import Path
import json
import platform
import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
rng = np.random.default_rng(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILENAME = "online_shoppers_intention.csv"  # ganti jika nama file CSV kamu berbeda
DATA_PATH = BASE_DIR / "data" / "raw" / RAW_FILENAME
OUT_DIR = BASE_DIR / "outputs"

TARGET = "Revenue"
NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]
CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

VERSIONS = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scikit_learn": sklearn.__version__,
}


def load_and_clean_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df_raw = pd.read_csv(path)
    df_clean = df_raw.drop_duplicates().copy()
    if TARGET in df_clean.columns:
        df_clean[TARGET] = df_clean[TARGET].astype(int)
    for col in CATEGORICAL_FEATURES:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(str)
    return df_clean


def build_preprocessor(
    numeric_features=NUMERIC_FEATURES,
    categorical_features=CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical_features),
    ])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_clean_data(DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    preprocessor = build_preprocessor()

    models = {
        "baseline_prior": DummyClassifier(strategy="prior", random_state=SEED),
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "decision_tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        "gradient_boosting": GradientBoostingClassifier(random_state=SEED),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_rows = []
    for name, est in models.items():
        pipe = Pipeline([("prep", clone(preprocessor)), ("model", est)])
        start = time.time()
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1", "accuracy": "accuracy"},
            n_jobs=-1,
        )
        elapsed = time.time() - start
        cv_rows.append({
            "model": name,
            "roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
            "roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
            "pr_auc_mean": round(float(scores["test_pr_auc"].mean()), 4),
            "pr_auc_std": round(float(scores["test_pr_auc"].std()), 4),
            "f1_mean": round(float(scores["test_f1"].mean()), 4),
            "f1_std": round(float(scores["test_f1"].std()), 4),
            "accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "accuracy_std": round(float(scores["test_accuracy"].std()), 4),
            "fit_time_s": round(float(elapsed), 4),
        })

    cv_df = pd.DataFrame(cv_rows).sort_values("roc_auc_mean", ascending=False)
    cv_df.to_csv(OUT_DIR / "cv_results.csv", index=False)

    gb_pipe = Pipeline([
        ("prep", clone(preprocessor)),
        ("model", GradientBoostingClassifier(random_state=SEED)),
    ])
    grid = GridSearchCV(
        gb_pipe,
        param_grid={
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 4],
            "model__n_estimators": [100, 150],
        },
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    proba_test = best_model.predict_proba(X_test)[:, 1]
    pred_test_05 = (proba_test >= 0.50).astype(int)

    summary = {
        "versions": VERSIONS,
        "clean_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "best_params": grid.best_params_,
        "best_cv_roc_auc": round(float(grid.best_score_), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, proba_test)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, proba_test)), 4),
        "test_accuracy_05": round(float(accuracy_score(y_test, pred_test_05)), 4),
        "test_f1_05": round(float(f1_score(y_test, pred_test_05)), 4),
        "confusion_matrix_05": confusion_matrix(y_test, pred_test_05).tolist(),
    }
    (OUT_DIR / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()