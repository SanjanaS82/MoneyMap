"""

Purpose:
- Load cleaned data
- Create TF-IDF features from desc_clean
- Add simple numerical features (Amount bins, is_credit)
- Save the vectorizer & combined feature matrix for model training

"""

import os
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import KBinsDiscretizer

# ---------- CONFIG ----------
DATA_IN = "data/transactions_cleaned.csv"
ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

TFIDF_FILE = os.path.join(ARTIFACTS_DIR, "tfidf_vectorizer.joblib")
FEATURES_FILE = os.path.join(ARTIFACTS_DIR, "features.npz")
META_FILE = os.path.join(ARTIFACTS_DIR, "metadata.csv")
# ----------------------------


def load_data(path):
    df = pd.read_csv(path)
    print(f"Loaded cleaned data: {df.shape[0]} rows, {df.shape[1]} columns")
    if "desc_clean" not in df.columns:
        raise ValueError("Missing 'desc_clean' column. Run data_cleaning.py first.")
    return df


def make_tfidf_features(df):
    vect = TfidfVectorizer(
        max_features=2000,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
    )
    X_text = vect.fit_transform(df["desc_clean"].fillna(""))
    joblib.dump(vect, TFIDF_FILE)
    print(f"Saved TF-IDF vectorizer -> {TFIDF_FILE}")
    print(f"TF-IDF matrix shape: {X_text.shape}")
    return X_text


def make_amount_bins(df, n_bins=5):
    kb = KBinsDiscretizer(n_bins=n_bins, encode="onehot-dense", strategy="quantile")
    amounts = df["Amount"].fillna(0).values.reshape(-1, 1)
    binned = kb.fit_transform(amounts)  
    print(f"Amount bins shape: {binned.shape}")
    return kb, sparse.csr_matrix(binned)


def make_is_credit(df):
    flags = (df["Type"].str.lower() == "credit").astype(int).values.reshape(-1, 1)
    return sparse.csr_matrix(flags)


def main():
    df = load_data(DATA_IN)

    # --- Text features ---
    X_text = make_tfidf_features(df)

    # --- Simple numerical features ---
    kb, X_amt = make_amount_bins(df)   
    joblib.dump(kb, os.path.join(ARTIFACTS_DIR, "amount_binner.joblib"))
    print(f"Saved amount binner -> {os.path.join(ARTIFACTS_DIR, 'amount_binner.joblib')}")

    X_credit = make_is_credit(df)

    # Combine all feature blocks (sparse)
    X_all = sparse.hstack([X_text, X_amt, X_credit], format="csr")
    print(f"Combined feature matrix shape: {X_all.shape}")

    # Save combined features
    sparse.save_npz(FEATURES_FILE, X_all)
    df[["TransactionID", "Category"]].to_csv(META_FILE, index=False)
    print(f"Saved features -> {FEATURES_FILE}")
    print(f"Saved metadata -> {META_FILE}")
    print("Feature engineering complete ")


if __name__ == "__main__":
    main()
