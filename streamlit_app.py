# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="SME Credit Risk Scoring", layout="wide")

ART_DIR = Path("./artifacts")
MODEL_PATH = ART_DIR / "rf_model.joblib"
THRESHOLD_PATH = ART_DIR / "threshold.txt"

# Columns that should NOT be sent to the model pipeline (targets/IDs)
NON_FEATURE_COLS = {
    "Company", "Name", "Symbol", "Ticker",
    "Binary Rating", "Binary_Rating", "BinaryRating",
    "Rating", "Rating Date", "Rating_Date", "Date",
}

# ---------- Rating scale (editable) ----------
# Map probability of BAD -> letter rating. Tune for your portfolio.
RATING_BUCKETS = [
    (0.02, "AAA"),
    (0.05, "AA"),
    (0.10, "A"),
    (0.20, "BBB"),
    (0.35, "BB"),
    (0.60, "B"),
    (1.01, "CCC"),  # catch-all
]

def prob_to_rating(p_bad: float) -> str:
    for upper, label in RATING_BUCKETS:
        if p_bad < upper:
            return label
    return "CCC"


# ---------- Column harmonization ----------
# Map short/alt names -> training-time raw column names
ALIASES = {
    "Debt/Equity": "Debt/Equity Ratio",
    "Long-term Debt/Capital": "Long-term Debt / Capital",
    "ROE": "ROE - Return On Equity",
    "ROA": "ROA - Return On Assets",
    "ROI": "ROI - Return On Investment",
    # same names listed for clarity:
    "EBITDA Margin": "EBITDA Margin",
    "EBIT Margin": "EBIT Margin",
    "Operating Margin": "Operating Margin",
    "Gross Margin": "Gross Margin",
    "Net Profit Margin": "Net Profit Margin",
    "Pre-Tax Profit Margin": "Pre-Tax Profit Margin",
    "Asset Turnover": "Asset Turnover",
    "Operating Cash Flow Per Share": "Operating Cash Flow Per Share",
    "Free Cash Flow Per Share": "Free Cash Flow Per Share",
    "Return On Tangible Equity": "Return On Tangible Equity",
    "Sector": "Sector",
    "SIC Code": "SIC Code",
    "Corporation": "Corporation",
    "Rating Agency": "Rating Agency",
    "CIK": "CIK",
}

def expected_raw_columns(model):
    """Return the raw feature column names seen during training by the preprocessor."""
    pre = model.named_steps["pre"]
    # we constructed with named transformers 'num' and 'cat'
    num_cols = list(pre.named_transformers_["num"].feature_names_in_)
    # For cat, we stored actual raw col list in transformer configuration:
    cat_cols = pre.transformers_[1][2]  # ('cat', pipeline, [cat cols])
    cat_cols = list(cat_cols) if isinstance(cat_cols, (list, tuple)) else list(cat_cols)
    return num_cols + cat_cols

def harmonize_columns(df, model):
    """Rename, add missing, and reorder columns to match training schema."""
    # rename via aliases if present
    rename_map = {src: dst for src, dst in ALIASES.items() if src in df.columns and src != dst}
    if rename_map:
        df = df.rename(columns=rename_map)

    cols_expected = expected_raw_columns(model)

    # add any missing expected columns as NaN (imputer fills later)
    for c in cols_expected:
        if c not in df.columns:
            df[c] = np.nan

    # keep only expected and in expected order
    df = df[cols_expected]
    return df


# ---------- Manual Entry fields (use training names to avoid mismatch) ----------
FORM_FIELDS = {
    # numeric: "Column Name": (label, default, min, max, step)
    "Current Ratio": ("Current Ratio", 1.5, 0.0, 10.0, 0.01),
    "Debt/Equity Ratio": ("Debt/Equity Ratio", 0.8, 0.0, 10.0, 0.01),
    "Net Profit Margin": ("Net Profit Margin", 8.0, -100.0, 100.0, 0.1),
    "Pre-Tax Profit Margin": ("Pre-Tax Profit Margin", 10.0, -100.0, 100.0, 0.1),
    "EBITDA Margin": ("EBITDA Margin", 15.0, -100.0, 100.0, 0.1),
    "ROE - Return On Equity": ("ROE - Return On Equity", 12.0, -100.0, 100.0, 0.1),
    "ROA - Return On Assets": ("ROA - Return On Assets", 6.0, -100.0, 100.0, 0.1),
    "ROI - Return On Investment": ("ROI - Return On Investment", 10.0, -100.0, 100.0, 0.1),
    "Long-term Debt / Capital": ("Long-term Debt / Capital", 0.3, 0.0, 1.0, 0.01),
    "EBIT Margin": ("EBIT Margin", 12.0, -100.0, 100.0, 0.1),
    "Operating Margin": ("Operating Margin", 14.0, -100.0, 100.0, 0.1),
    "Gross Margin": ("Gross Margin", 35.0, -100.0, 100.0, 0.1),
    "Asset Turnover": ("Asset Turnover", 1.0, 0.0, 10.0, 0.01),
    "Operating Cash Flow Per Share": ("Operating Cash Flow Per Share", 1.0, -1000.0, 1000.0, 0.1),
    "Free Cash Flow Per Share": ("Free Cash Flow Per Share", 0.5, -1000.0, 1000.0, 0.1),
    "Return On Tangible Equity": ("Return On Tangible Equity", 10.0, -100.0, 100.0, 0.1),
}

CATEGORICAL_FIELDS = {
    # name: (label, options)
    "Sector": ("Sector", ["Manufacturing", "Services", "Retail", "Technology", "Energy", "Other"]),
    "SIC Code": ("SIC Code", ["2000", "3500", "4900", "7372", "9999"]),
    "Corporation": ("Corporation", ["Yes", "No"]),
    "Rating Agency": ("Rating Agency", ["S&P", "Moody's", "Fitch", "Other"]),
    "CIK": ("CIK", ["000000", "999999"]),
}


@st.cache_resource
def load_model_and_threshold():
    if not MODEL_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    thr = 0.5
    if THRESHOLD_PATH.exists():
        try:
            thr = float(THRESHOLD_PATH.read_text().strip())
        except Exception:
            pass
    return model, thr


st.title("SME Credit Risk Scoring")
rf_model, calibrated_threshold = load_model_and_threshold()

if rf_model is None:
    st.error(
        "Model not found. First run training:\n\n"
        "`python credit_risk_app.py train --data ./corporateCreditRatingWithFinancialRatios.csv --outdir ./artifacts`"
    )
    st.stop()

tabs = st.tabs(["Upload CSV", "Manual Entry", "Schema Debug"])

# ---------- Tab 1: Upload CSV ----------
with tabs[0]:
    st.subheader("Batch Scoring via CSV")
    st.caption("The app drops target/ID columns, harmonizes names, and scores the rest.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"], key="csv_uploader")
    if uploaded:
        df = pd.read_csv(uploaded)

        # drop targets/IDs first
        X = df.drop(columns=[c for c in df.columns if c in NON_FEATURE_COLS], errors="ignore")
        # harmonize columns -> match training schema
        X = harmonize_columns(X, rf_model)

        proba = rf_model.predict_proba(X)[:, 1]
        thr = calibrated_threshold if calibrated_threshold is not None else 0.5
        preds = (proba >= thr).astype(int)
        ratings = [prob_to_rating(p) for p in proba]

        out = df.copy()
        out["pred_bad_proba"] = proba
        out["pred_bad_label"] = preds
        out["mapped_rating"] = ratings

        st.dataframe(out.head(20))
        st.caption(f"Using threshold for BAD label: {thr:.4f}")

        st.download_button(
            "Download predictions CSV",
            out.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )

# ---------- Tab 2: Manual Entry ----------
with tabs[1]:
    st.subheader("Single Company — Manual Entry")
    st.caption(
        "Enter the company’s key ratios and optional categories. "
        "We’ll output probability of BAD and a mapped letter rating."
    )

    with st.form("manual_form"):
        cols_num = st.columns(3)
        num_values = {}
        i = 0
        for key, (label, default, vmin, vmax, step) in FORM_FIELDS.items():
            with cols_num[i % 3]:
                num_values[key] = st.number_input(
                    label, value=float(default), min_value=float(vmin),
                    max_value=float(vmax), step=float(step)
                )
            i += 1

        cols_cat = st.columns(2)
        cat_values = {}
        j = 0
        for key, (label, options) in CATEGORICAL_FIELDS.items():
            with cols_cat[j % 2]:
                cat_values[key] = st.selectbox(label, options, index=0)
            j += 1

        submitted = st.form_submit_button("Score Company")

    if submitted:
        row = {**num_values, **cat_values}
        single = pd.DataFrame([row])

        # drop targets/IDs and harmonize to training schema
        single = single.drop(columns=[c for c in single.columns if c in NON_FEATURE_COLS], errors="ignore")
        single = harmonize_columns(single, rf_model)

        proba_single = rf_model.predict_proba(single)[:, 1][0]
        thr = calibrated_threshold if calibrated_threshold is not None else 0.5
        label_single = int(proba_single >= thr)
        rating_single = prob_to_rating(proba_single)

        st.markdown("### Result")
        st.metric("Predicted Probability of BAD", f"{proba_single:.4f}")
        st.metric("Mapped Credit Rating", rating_single)
        st.caption(f"(Binary label using threshold {thr:.4f}: {'BAD (1)' if label_single==1 else 'GOOD (0)'})")

        st.markdown("#### Inputs used")
        st.json(row, expanded=False)

# ---------- Tab 3: Schema Debug ----------
with tabs[2]:
    st.subheader("Training Schema (raw feature columns)")
    try:
        cols_expected = expected_raw_columns(rf_model)
        st.write(f"Model expects {len(cols_expected)} raw columns (after dropping targets/IDs):")
        st.code("\n".join(cols_expected), language="text")
    except Exception as e:
        st.error(f"Could not fetch expected columns: {e}")

st.divider()
with st.expander("About the rating mapping"):
    st.write(
        "We map the model’s predicted probability of BAD to a letter rating. "
        "These cutoffs are heuristic and should be calibrated to your portfolio’s observed default frequencies. "
        "Edit `RATING_BUCKETS` in this file to adjust the scale."
    )
    st.code(
        "RATING_BUCKETS = [\n"
        "    (0.02, 'AAA'),\n"
        "    (0.05, 'AA'),\n"
        "    (0.10, 'A'),\n"
        "    (0.20, 'BBB'),\n"
        "    (0.35, 'BB'),\n"
        "    (0.60, 'B'),\n"
        "    (1.01, 'CCC'),\n"
        "]",
        language="python",
    )
