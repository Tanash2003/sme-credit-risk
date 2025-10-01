import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib


# ---------- Utilities ----------

NON_FEATURE_COLS = {
    # identifiers / targets commonly present
    "Company",
    "Name",
    "Symbol",
    "Ticker",
    "Binary Rating",
    "Binary_Rating",
    "BinaryRating",
    "Rating",
    "Rating Date",
    "Rating_Date",
    "Date",
    # keep Sector/SIC if you want model to use them (categorical)
    # "Sector",
    # "SIC Code",
    # "SIC_Code",
}

def infer_target(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """
    Prefer 'Binary Rating' if present (expects values like 'good'/'bad' or 1/0).
    Otherwise, derive a binary target from 'Rating' by mapping:
      investment grade -> 0 (good), below-IG -> 1 (bad)
    You can edit the mapping as needed.
    """
    # Case 1: direct binary column
    for col in ["Binary Rating", "Binary_Rating", "BinaryRating"]:
        if col in df.columns:
            y_raw = df[col]
            if y_raw.dtype == "O":
                y = y_raw.astype(str).str.strip().str.lower().map(
                    {"good": 0, "bad": 1, "0": 0, "1": 1}
                )
                # if still NaN, try a direct int conversion fallback
                if y.isna().any():
                    try:
                        y = y_raw.astype(int)
                    except Exception:
                        pass
            else:
                y = y_raw
            y = y.astype(int)
            return y, col

    # Case 2: build from 'Rating'
    if "Rating" in df.columns:
        rating_str = df["Rating"].astype(str).str.upper().str.strip()
        # simple mapping: IG (AAA..BBB) -> 0, non-IG (BB..C/D) -> 1
        def to_bad(r):
            # adjust as needed for your dataset
            ig_prefixes = ("AAA", "AA", "A", "BBB")
            if any(r.startswith(p) for p in ig_prefixes):
                return 0
            else:
                return 1
        y = rating_str.map(to_bad).astype(int)
        return y, "Rating"

    raise ValueError(
        "Could not infer target. Provide a 'Binary Rating' column or a 'Rating' column."
    )


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    """
    Build a preprocessing pipeline:
      - numeric: impute median, standardize
      - categorical: impute most_frequent, one-hot encode
    """
    # choose features by dtype
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_pipe = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    pre = ColumnTransformer(
        transformers=[("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return pre, num_cols, cat_cols


def evaluate(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    metrics = {
        "accuracy": float((preds == y_test).mean()),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "report": classification_report(y_test, preds, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }
    return metrics


def calibrate_threshold(proba: np.ndarray, desired_bad_rate: float) -> float:
    """
    Choose a probability threshold so that roughly 'desired_bad_rate' of cases are predicted bad.
    If desired_bad_rate=0.05, we mark top 5% highest probabilities as bad.
    """
    desired_bad_rate = np.clip(desired_bad_rate, 0.0, 1.0)
    if desired_bad_rate == 0.0:
        return 1.0
    if desired_bad_rate == 1.0:
        return 0.0
    q = 1.0 - desired_bad_rate
    return float(np.quantile(proba, q))


def rf_feature_importances(rf_pipeline: Pipeline, num_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    """
    Extract feature importances from the RandomForest pipeline (after OHE).
    """
    pre: ColumnTransformer = rf_pipeline.named_steps["pre"]
    rf: RandomForestClassifier = rf_pipeline.named_steps["clf"]

    # get feature names from the preprocessor
    feature_names = []
    # numeric names
    feature_names.extend(num_cols)
    # categorical expanded names
    ohe = pre.named_transformers_["cat"].named_steps["ohe"]
    cat_expanded = ohe.get_feature_names_out(cat_cols).tolist()
    feature_names.extend(cat_expanded)

    imps = rf.feature_importances_
    df_imp = pd.DataFrame({"feature": feature_names, "importance": imps})
    df_imp = df_imp.sort_values("importance", ascending=False, ignore_index=True)
    return df_imp


# ---------- Commands ----------

def cmd_train(args):
    data_path = Path(args.data)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    y, target_used = infer_target(df)

    # drop explicit non-feature columns + the target column used
    drop_cols = set(NON_FEATURE_COLS)
    drop_cols.add(target_used)
    X = df.drop(columns=[c for c in df.columns if c in drop_cols], errors="ignore")

    # keep rows with non-missing target
    mask = ~y.isna()
    X, y = X.loc[mask].copy(), y.loc[mask].astype(int).copy()

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # preprocessor
    pre, num_cols, cat_cols = build_preprocessor(X_train)

    # models
    lr = Pipeline(
        steps=[
            ("pre", pre),
            ("clf", LogisticRegression(max_iter=500, n_jobs=None)),
        ]
    )

    rf = Pipeline(
        steps=[
            ("pre", pre),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_split=4,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ]
    )

    # fit
    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    # evaluate
    lr_metrics = evaluate(lr, X_test, y_test)
    rf_metrics = evaluate(rf, X_test, y_test)

    # threshold calibration (domain adaptation idea for Indian SMEs)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    threshold = calibrate_threshold(rf_proba, args.bad_rate_target)

    results = {
        "target_column_used": target_used,
        "logistic": lr_metrics,
        "random_forest": rf_metrics,
        "calibrated_threshold_for_bad_rate": args.bad_rate_target,
        "threshold_value": threshold,
    }

    # feature importances for RF
    fi = rf_feature_importances(rf, *build_preprocessor(X_train)[1:])
    fi_path = outdir / "feature_importances.csv"
    fi.to_csv(fi_path, index=False)

    # save models + metrics + threshold
    joblib.dump(lr, outdir / "lr_model.joblib")
    joblib.dump(rf, outdir / "rf_model.joblib")
    with open(outdir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(outdir / "threshold.txt", "w") as f:
        f.write(str(threshold))

    # print summary
    print("\n=== Training complete ===")
    print(f"Target used: {target_used}")
    print(f"Logistic  -> Acc: {lr_metrics['accuracy']:.3f}, ROC AUC: {lr_metrics['roc_auc']:.3f}")
    print(f"RandomForest -> Acc: {rf_metrics['accuracy']:.3f}, ROC AUC: {rf_metrics['roc_auc']:.3f}")
    print(f"Calibrated threshold (bad_rate={args.bad_rate_target:.2%}): {threshold:.4f}")
    print(f"Saved: {outdir/'lr_model.joblib'}, {outdir/'rf_model.joblib'}")
    print(f"Metrics: {outdir/'metrics.json'}")
    print(f"Feature importances: {fi_path}")


def cmd_predict(args):
    model_path = Path(args.model)
    input_path = Path(args.input)
    output_path = Path(args.output)
    threshold_path = Path(args.threshold) if args.threshold else None

    model: Pipeline = joblib.load(model_path)
    df = pd.read_csv(input_path)

    # try to drop obvious target cols
    X = df.drop(columns=[c for c in df.columns if c in NON_FEATURE_COLS], errors="ignore")

    proba = model.predict_proba(X)[:, 1]
    preds = (proba >= 0.5).astype(int)

    if threshold_path and threshold_path.exists():
        thr = float(threshold_path.read_text().strip())
        preds = (proba >= thr).astype(int)

    out = df.copy()
    out["pred_bad_proba"] = proba
    out["pred_bad_label"] = preds
    out.to_csv(output_path, index=False)
    print(f"Saved predictions -> {output_path}")


def parse_args():
    p = argparse.ArgumentParser(description="SME Credit Risk Modelling (train/predict)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train models and save artifacts")
    p_train.add_argument("--data", required=True, help="Path to training CSV")
    p_train.add_argument("--outdir", default="artifacts", help="Output directory")
    p_train.add_argument("--bad_rate_target", type=float, default=0.05,
                         help="Desired proportion of 'bad' after threshold calibration (0-1)")
    p_train.set_defaults(func=cmd_train)

    p_pred = sub.add_parser("predict", help="Batch score a CSV with a saved model")
    p_pred.add_argument("--model", required=True, help="Path to joblib pipeline")
    p_pred.add_argument("--input", required=True, help="Input CSV to score")
    p_pred.add_argument("--output", required=True, help="Where to write predictions CSV")
    p_pred.add_argument("--threshold", help="Optional path to a threshold.txt to apply")
    p_pred.set_defaults(func=cmd_predict)

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.func(args)
