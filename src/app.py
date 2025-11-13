
"""
Streamlit frontend for MoneyMap - AI Expense Categorizer

Expected artifacts (in artifacts/):
- tfidf_vectorizer.joblib
- amount_binner.joblib
- model_best.joblib
- label_encoder.joblib

This app:
- Single-input prediction (text + amount + date + type)
- Batch CSV upload & predict
- Shows visuals produced by src/visualization.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
from scipy import sparse
from pathlib import Path

# Try to import your visualization helpers — show exact error if it fails
try:
    from visualization import (
        load_cleaned,
        plot_pie_spend_by_category,
        plot_monthly_trend,
        plot_top_merchants,
        top_category_insight,
        monthly_change_insight,
    )
    VIS_AVAILABLE = True
except Exception as e:
    import traceback
    print("=== VISUALIZATION IMPORT ERROR ===")
    traceback.print_exc()
    VIS_AVAILABLE = False


ART_DIR = Path("artifacts")
VECT_PATH = ART_DIR / "tfidf_vectorizer.joblib"
AMOUNT_BIN_PATH = ART_DIR / "amount_binner.joblib"
MODEL_PATH = ART_DIR / "model_best.joblib"
LABEL_ENC_PATH = ART_DIR / "label_encoder.joblib"
MERCHANT_ORDER_PATH = ART_DIR / "merchant_keyword_order.joblib"  # optional

st.set_page_config(page_title="MoneyMap — Expense Categorizer", layout="wide")

# --- Utilities ---
@st.cache_resource
def load_artifacts():
    artifacts = {}
    artifacts['vect'] = joblib.load(VECT_PATH)
    artifacts['model'] = joblib.load(MODEL_PATH)
    artifacts['label_enc'] = joblib.load(LABEL_ENC_PATH)
    # optional transformers
    if AMOUNT_BIN_PATH.exists():
        artifacts['amount_binner'] = joblib.load(AMOUNT_BIN_PATH)
    else:
        artifacts['amount_binner'] = None
    if MERCHANT_ORDER_PATH.exists():
        artifacts['merchant_order'] = joblib.load(MERCHANT_ORDER_PATH)
    else:
        artifacts['merchant_order'] = None
    return artifacts

def clean_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r'http\S+', ' ', s)
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def build_feature_vector(desc_clean, amount, tx_type, date_str, artifacts):
    # TF-IDF
    X_text = artifacts['vect'].transform([desc_clean])  # sparse

    # Amount bins
    if artifacts.get('amount_binner') is not None:
        try:
            amt_binned = artifacts['amount_binner'].transform(np.array([[amount]]))
            X_amt = sparse.csr_matrix(amt_binned)
        except Exception:
            # fallback: zeros of expected bin shape
            n_bins = artifacts['amount_binner'].n_bins_ if hasattr(artifacts['amount_binner'], 'n_bins_') else 4
            X_amt = sparse.csr_matrix(np.zeros((1, n_bins)))
    else:
        X_amt = sparse.csr_matrix(np.zeros((1, 4)))  # default 4 bins if absent

    # Merchant flags (optional) - if not present create zero cols
    if artifacts.get('merchant_order') is not None:
        keywords = artifacts['merchant_order']  # list of keys used during training
        flags = np.zeros((1, len(keywords)), dtype=int)
        for j, key in enumerate(keywords):
            flags[0, j] = int(key in desc_clean)
        X_merchant = sparse.csr_matrix(flags)
    else:
        X_merchant = sparse.csr_matrix(np.zeros((1, 0)))  # empty

    
    # is_credit flag
    is_credit = int(str(tx_type).lower() == "credit")
    X_credit = sparse.csr_matrix(np.array([[is_credit]]))

    # Concatenate features in SAME order as training: [TF-IDF | amount_bins | (optional merchant_flags) | is_credit]
    blocks = [X_text, X_amt]
    if X_merchant.shape[1] > 0:
        blocks.append(X_merchant)
    blocks.append(X_credit)
    X_input = sparse.hstack(blocks, format='csr')
    return X_input


def predict_single(desc, amount, tx_type, date_str, artifacts):
    desc_clean = clean_text(desc)
    X = build_feature_vector(desc_clean, amount, tx_type, date_str, artifacts)

    # Check feature length vs model
    model = artifacts['model']
    expected = getattr(model, "n_features_in_", None)
    if expected is not None and X.shape[1] != expected:
        # try to pad zeros if shorter
        if X.shape[1] < expected:
            pad = sparse.csr_matrix(np.zeros((1, expected - X.shape[1])))
            X = sparse.hstack([X, pad], format='csr')
        else:
            # If longer, truncate (rare) — cut off engineered features from the end
            X = X[:, :expected]
    pred_idx = model.predict(X)[0]
    pred_label = artifacts['label_enc'].inverse_transform([pred_idx])[0]
    return pred_label

def batch_predict(df_in: pd.DataFrame, artifacts):
    # expects columns: Description, Amount, Type, Date (Date optional)
    df = df_in.copy()
    df['desc_clean'] = df['Description'].apply(clean_text)
    features = []
    for _, row in df.iterrows():
        X = build_feature_vector(row['desc_clean'], row.get('Amount', 0.0), row.get('Type', 'debit'), row.get('Date', ''), artifacts)
        features.append(X)
    # stack vertically
    X_stack = sparse.vstack(features, format='csr')
    # pad/truncate to model expected dims if needed
    model = artifacts['model']
    expected = getattr(model, "n_features_in_", None)
    if expected is not None:
        if X_stack.shape[1] < expected:
            pad = sparse.csr_matrix(np.zeros((X_stack.shape[0], expected - X_stack.shape[1])))
            X_stack = sparse.hstack([X_stack, pad], format='csr')
        elif X_stack.shape[1] > expected:
            X_stack = X_stack[:, :expected]
    preds = model.predict(X_stack)
    labels = artifacts['label_enc'].inverse_transform(preds)
    df_out = df.copy()
    df_out['PredictedCategory'] = labels
    return df_out

# --- App UI ---
st.title("MoneyMap — AI Expense Categorizer")
st.write("Quickly classify a transaction and view spending analytics.")

artifacts = load_artifacts()

col1, col2 = st.columns([1, 1])

with col1:
    st.header("Single transaction prediction")
    desc = st.text_input("Transaction description", value="Ex: Swiggy order #112")
    amount = st.number_input("Amount (INR)", value=250.0, min_value=0.0, step=1.0)
    tx_type = st.selectbox("Type", options=["debit", "credit"], index=0)
    date = st.date_input("Date")
    if st.button("Predict"):
        with st.spinner("Predicting..."):
            pred = predict_single(desc, amount, tx_type, str(date), artifacts)
        st.success(f"Predicted category: **{pred}**")

with col2:
    st.header("Batch predict via CSV upload")
    st.write("Upload CSV with columns: Description, Amount, Type, Date (Date optional).")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        st.write("Preview:", df_in.head())
        if st.button("Run batch prediction"):
            with st.spinner("Predicting..."):
                df_out = batch_predict(df_in, artifacts)
            st.success("Done — preview below.")
            st.dataframe(df_out.head(50))
            csv = df_out.to_csv(index=False)
            st.download_button("Download predictions CSV", csv, file_name="predictions.csv")

st.markdown("---")

# Visuals section
if VIS_AVAILABLE:
    st.header("Analytics")
    df_cleaned = load_cleaned()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Spending by Category")
        fig1, path1 = plot_pie_spend_by_category(df_cleaned, save_html=False)
        st.plotly_chart(fig1, use_container_width=True)
        st.write(top_category_insight(df_cleaned))
    with c2:
        st.subheader("Monthly Spend Trend")
        fig2, path2 = plot_monthly_trend(df_cleaned, save_html=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Top merchants")
    fig3, path3 = plot_top_merchants(df_cleaned, save_html=False)
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown("**Quick insights**")
    st.write(" -", top_category_insight(df_cleaned))
    st.write(" -", monthly_change_insight(df_cleaned))
else:
    st.info("Visualization module not available. Make sure src/visualization.py is present and working.")

st.markdown("---")
st.write("Built with ❤️ — Sanjana S.")
