# train_with_graphs.py
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve
)
import joblib

NON_FEATURE_COLS = {
    "Company","Name","Symbol","Ticker",
    "Binary Rating","Binary_Rating","BinaryRating",
    "Rating","Rating Date","Rating_Date","Date",
}

def infer_target(df: pd.DataFrame):
    for col in ["Binary Rating","Binary_Rating","BinaryRating"]:
        if col in df.columns:
            y = df[col]
            if y.dtype == "O":
                y = y.astype(str).str.strip().str.lower().map({"good":0,"bad":1,"0":0,"1":1})
                if y.isna().any():
                    try: y = df[col].astype(int)
                    except: pass
            return y.astype(int), col
    if "Rating" in df.columns:
        r = df["Rating"].astype(str).str.upper().str.strip()
        def to_bad(x):
            return 0 if x.startswith(("AAA","AA","A","BBB")) else 1
        return r.map(to_bad).astype(int), "Rating"
    raise ValueError("Need a 'Binary Rating' or 'Rating' column.")

def build_preprocessor(X: pd.DataFrame):
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    pre = ColumnTransformer(
        [("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)],
        remainder="drop", verbose_feature_names_out=False
    )
    return pre, num_cols, cat_cols

def calibrate_threshold(proba: np.ndarray, desired_bad_rate: float) -> float:
    desired_bad_rate = float(np.clip(desired_bad_rate, 0, 1))
    if desired_bad_rate == 0: return 1.0
    if desired_bad_rate == 1: return 0.0
    return float(np.quantile(proba, 1.0 - desired_bad_rate))

def evaluate(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:,1]
    preds = (proba >= 0.5).astype(int)
    return {
        "accuracy": float((preds==y_test).mean()),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "report": classification_report(y_test, preds, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "proba": proba,  # for curves
    }

def ensure_dirs(artifacts_dir: Path):
    plots = artifacts_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    return plots

def plot_class_balance(y, save_path: Path):
    plt.figure(figsize=(5,4))
    counts = pd.Series(y).value_counts().sort_index()
    counts.index = counts.index.map({0:"Good (0)", 1:"Bad (1)"})
    sns.barplot(x=counts.index, y=counts.values)
    plt.title("Class Balance")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_corr_heatmap(df_num: pd.DataFrame, save_path: Path, top=30):
    # choose top variance numeric columns for readability
    if df_num.shape[1] > top:
        var = df_num.var().sort_values(ascending=False).head(top).index
        df_num = df_num[var]
    corr = df_num.corr(numeric_only=True)
    plt.figure(figsize=(10,8))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap (top variance numeric features)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_selected_histograms(df: pd.DataFrame, save_path: Path):
    # common ratio names – plot what exists
    candidates = [
        "Current Ratio","Debt/Equity","Net Profit Margin","Pre-Tax Profit Margin",
        "EBITDA Margin","ROE","ROA","ROI","Long-term Debt/Capital"
    ]
    cols = [c for c in candidates if c in df.columns]
    if not cols:
        return
    n = len(cols)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    plt.figure(figsize=(4*ncols, 3*nrows))
    for i, c in enumerate(cols, 1):
        plt.subplot(nrows, ncols, i)
        sns.histplot(df[c].dropna(), bins=30, kde=True)
        plt.title(c)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_roc_curves(y_test, lr_proba, rf_proba, save_path: Path):
    plt.figure(figsize=(6,5))
    for name, proba in [("Logistic", lr_proba), ("RandomForest", rf_proba)]:
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0,1],[0,1],"k--", lw=1)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_rf_feature_importance(rf_pipeline, X: pd.DataFrame, save_path: Path, top=15):
    pre: ColumnTransformer = rf_pipeline.named_steps["pre"]
    rf: RandomForestClassifier = rf_pipeline.named_steps["clf"]
    num_cols = pre.transformers_[0][2]
    cat_cols = [c for c in X.columns if c not in num_cols]
    ohe = pre.named_transformers_["cat"].named_steps["ohe"]
    feature_names = list(num_cols) + ohe.get_feature_names_out(cat_cols).tolist()
    imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False).head(top)
    plt.figure(figsize=(8, max(4, 0.35*top)))
    sns.barplot(x=imp.values, y=imp.index)
    plt.title("RandomForest Feature Importance (Top 15)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def main():
    ap = argparse.ArgumentParser("Train with EDA graphs")
    ap.add_argument("--data", required=True, help="Path to CSV")
    ap.add_argument("--outdir", default="artifacts", help="Where to write models/plots")
    ap.add_argument("--bad_rate_target", type=float, default=0.05, help="Desired bad rate for threshold calibration")
    args = ap.parse_args()

    data_path = Path(args.data)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    plots_dir = ensure_dirs(outdir)

    df = pd.read_csv(data_path)
    y, target = infer_target(df)

    # Drop obvious ID/target cols from X
    X = df.drop(columns=[c for c in df.columns if c in NON_FEATURE_COLS | {target}], errors="ignore")

    # ===== EDA plots =====
    print("Generating EDA plots…")
    plot_class_balance(y, plots_dir / "class_balance.png")

    num_df = X[[c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]].copy()
    if not num_df.empty:
        plot_corr_heatmap(num_df, plots_dir / "corr_heatmap_top30.png")
        plot_selected_histograms(df, plots_dir / "histograms_selected.png")

    # ===== Train/test split & preprocessing =====
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pre, _, _ = build_preprocessor(Xtr)

    lr = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=500))])
    rf = Pipeline([("pre", pre), ("clf", RandomForestClassifier(
        n_estimators=300, max_depth=None,
        min_samples_split=4, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1))])

    print("Training models…")
    lr.fit(Xtr, ytr)
    rf.fit(Xtr, ytr)

    # ===== Evaluation =====
    print("Evaluating…")
    lr_m = evaluate(lr, Xte, yte)
    rf_m = evaluate(rf, Xte, yte)

    plot_roc_curves(yte, lr_m["proba"], rf_m["proba"], plots_dir / "roc_curves.png")
    plot_rf_feature_importance(rf, Xtr, plots_dir / "rf_feature_importance_top15.png")

    # ===== Calibration & save =====
    thr = calibrate_threshold(rf_m["proba"], args.bad_rate_target)
    results = {
        "target_column_used": target,
        "logistic": {k:v for k,v in lr_m.items() if k!="proba"},
        "random_forest": {k:v for k,v in rf_m.items() if k!="proba"},
        "calibrated_threshold_for_bad_rate": args.bad_rate_target,
        "threshold_value": thr,
    }

    joblib.dump(lr, outdir / "lr_model.joblib")
    joblib.dump(rf, outdir / "rf_model.joblib")
    with open(outdir / "metrics.json","w") as f: json.dump(results, f, indent=2)
    with open(outdir / "threshold.txt","w") as f: f.write(str(thr))

    print("\n=== Done ===")
    print(f"Artifacts: {outdir}")
    print(f"Plots saved in: {plots_dir}")
    print(f"Threshold (bad_rate={args.bad_rate_target:.0%}): {thr:.4f}")

if __name__ == "__main__":
    main()
