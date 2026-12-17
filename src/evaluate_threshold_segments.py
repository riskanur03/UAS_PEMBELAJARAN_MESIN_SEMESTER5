from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline_train import (  # noqa: E402
    CATEGORICAL_FEATURES,
    DATA_PATH,
    NUMERIC_FEATURES,
    OUT_DIR,
    SEED,
    TARGET,
    VERSIONS,
    build_preprocessor,
    load_and_clean_data,
)


def main() -> None:
    print("Versi lingkungan:", VERSIONS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_clean_data(DATA_PATH)
    feature_cols = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c in df.columns]
    X = df[feature_cols].copy()
    y = df[TARGET].astype(int).copy()

    # Split 80:20 sekali saja sebelum fitting
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    best_model = Pipeline([
        ("prep", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("model", GradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=4,
            n_estimators=100,
            random_state=SEED,
        )),
    ])
    best_model.fit(X_train, y_train)
    proba_test = best_model.predict_proba(X_test)[:, 1]

    # 1. Evaluasi threshold pada test set
    thresh_rows = []
    for th in [0.30, 0.50, 0.70]:
        pred = (proba_test >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        thresh_rows.append({
            "threshold": th,
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "specificity": round(float(specificity), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        })

    df_thresh = pd.DataFrame(thresh_rows)
    df_thresh.to_csv(OUT_DIR / "threshold_analysis.csv", index=False)
    print("\n=== ANALISIS THRESHOLD (TEST SET) ===")
    print(df_thresh.to_string(index=False))

    # 2. Analisis segmen pada test set (threshold 0.50)
    pred_05 = (proba_test >= 0.50).astype(int)
    eval_df = X_test.copy()
    eval_df["y_true"] = y_test.values
    eval_df["y_pred_05"] = pred_05
    eval_df["y_proba"] = proba_test

    seg_rows = []
    segments = [
        ("PageValues == 0", eval_df[eval_df["PageValues"] == 0]),
        ("PageValues > 0", eval_df[eval_df["PageValues"] > 0]),
        ("VisitorType == Returning_Visitor", eval_df[eval_df["VisitorType"] == "Returning_Visitor"]),
        ("VisitorType == New_Visitor", eval_df[eval_df["VisitorType"] == "New_Visitor"]),
        ("Month in {Nov, Dec}", eval_df[eval_df["Month"].isin(["Nov", "Dec"])]),
    ]

    for seg_name, sub in segments:
        if len(sub) == 0:
            continue
        yt = sub["y_true"]
        yp = sub["y_pred_05"]
        ypr = sub["y_proba"]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        seg_rows.append({
            "segment": seg_name,
            "n": int(len(sub)),
            "pos_rate": round(float(yt.mean()), 4),
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "precision_05": round(float(precision_score(yt, yp, zero_division=0)), 4),
            "recall_05": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "f1_05": round(float(f1_score(yt, yp, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(yt, ypr)), 4) if yt.nunique() > 1 else np.nan,
            "pr_auc": round(float(average_precision_score(yt, ypr)), 4) if yt.nunique() > 1 else np.nan,
        })

    df_seg = pd.DataFrame(seg_rows)
    df_seg.to_csv(OUT_DIR / "segment_analysis.csv", index=False)
    print("\n=== ANALISIS SEGMEN (TEST SET, THRESHOLD 0.50) ===")
    print(df_seg.to_string(index=False))


if __name__ == "__main__":
    main()