"""

Purpose:
- Load raw transactions CSV (data/transactions.csv).
- Inspect data (shape, dtypes, basic stats).
- Convert types (Date -> datetime, Amount -> numeric).
- Handle missing values.
- Create a cleaned text column 'desc_clean'.
- Produce a cleaned CSV: data/transactions_cleaned.csv


"""

import os
import re
import sys
from pathlib import Path

import pandas as pd

# ---------- CONFIG ----------
RAW_PATH = Path("data/transaction.csv")
CLEAN_PATH = Path("data/transactions_cleaned.csv")
# ----------------------------

def load_csv(path: Path) -> pd.DataFrame:
    """Load CSV and perform a quick sanity check."""
    if not path.exists():
        print(f"ERROR: data file not found: {path}")
        sys.exit(1)
    df = pd.read_csv(path)
    print(f"Loaded '{path}' -> rows: {len(df):,}, columns: {len(df.columns)}")
    return df

def inspect_df(df: pd.DataFrame):
    """Print useful inspection outputs to terminal."""
    print("\n=== HEAD (first 5 rows) ===")
    print(df.head().to_string(index=False))

    print("\n=== INFO ===")
    print(df.info())

    print("\n=== DESCRIPTION (numeric columns) ===")
    print(df.describe(include='number').to_string())

    print("\n=== NA SUMMARY ===")
    print(df.isnull().sum())

    # show sample unique values for key columns
    for col in ["Type", "Category"]:
        if col in df.columns:
            print(f"\nUnique values in '{col}': {df[col].unique().tolist()[:20]}")

def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Date -> datetime and Amount -> numeric, trim whitespace."""
    # Date
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce", infer_datetime_format=True)
        print(f"Converted 'Date' dtype -> {df['Date'].dtype}")

    # Amount
    if "Amount" in df.columns:
        # remove commas and whitespace then convert
        df["Amount"] = (
            df["Amount"]
            .astype(str)
            .str.replace(",", "")
            .str.strip()
        )
        df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
        print(f"Converted 'Amount' dtype -> {df['Amount'].dtype}")

    # Strip string columns of extra whitespace
    str_cols = df.select_dtypes(include='object').columns.tolist()
    for c in str_cols:
        df[c] = df[c].astype(str).str.strip()
    return df

def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values sensibly for this project."""
    # Drop rows with missing Description or Amount (cannot categorize)
    required = []
    if "Description" in df.columns:
        required.append("Description")
    if "Amount" in df.columns:
        required.append("Amount")

    if required:
        before = len(df)
        df = df.dropna(subset=required).reset_index(drop=True)
        after = len(df)
        print(f"Dropped {before - after} rows with missing {required}")

    # Fill missing Category with 'Unknown' (label for later)
    if "Category" in df.columns:
        df["Category"] = df["Category"].fillna("Unknown")

    # For any missing Type (debit/credit), try to infer from Amount sign
    if "Type" in df.columns and df["Type"].isnull().any():
        missing_mask = df["Type"].isnull()
        df.loc[missing_mask & (df["Amount"] > 0), "Type"] = "debit"
        df.loc[missing_mask & (df["Amount"] < 0), "Type"] = "credit"
        df["Type"] = df["Type"].fillna("unknown")
    return df

def clean_description_text(df: pd.DataFrame, src_col: str = "Description", out_col: str = "desc_clean") -> pd.DataFrame:
    """Create a normalized, cleaned version of the transaction description."""
    def _clean(s):
        if pd.isna(s):
            return ""
        s = str(s).lower()

        # remove URLs
        s = re.sub(r'http\S+', ' ', s)

        # remove all digits (order numbers, IDs, references)
        s = re.sub(r'\d+', ' ', s)

        # remove punctuation / non-letter characters (keep only letters)
        s = re.sub(r'[^a-z\s]', ' ', s)

        # collapse extra spaces
        s = re.sub(r'\s+', ' ', s).strip()

        return s


    df[out_col] = df[src_col].apply(_clean)
    print(f"Created cleaned text column '{out_col}' (sample):")
    print(df[[src_col, out_col]].head().to_string(index=False))
    return df

def basic_eda(df: pd.DataFrame):
    """Print a few EDA stats useful for this project."""
    print("\n=== BASIC EDA ===")
    # total debit spend and total credit
    if {"Amount", "Type"}.issubset(df.columns):
        debit_sum = df.loc[df["Type"].str.lower() == "debit", "Amount"].sum()
        credit_sum = df.loc[df["Type"].str.lower() == "credit", "Amount"].sum()
        print(f"Total debit spend: ₹{debit_sum:,.2f}")
        print(f"Total credit amount: ₹{credit_sum:,.2f}")

    # top merchants by frequency (use cleaned description)
    if "desc_clean" in df.columns:
        top = df["desc_clean"].value_counts().head(10)
        print("\nTop 10 description texts (by frequency):")
        print(top.to_string())

    # top categories by spend (if Category exists)
    if "Category" in df.columns:
        if "Type" in df.columns:
            spend_by_cat = df[df["Type"].str.lower() == "debit"].groupby("Category")["Amount"].sum().sort_values(ascending=False)
        else:
            spend_by_cat = df.groupby("Category")["Amount"].sum().sort_values(ascending=False)
        print("\nTop categories by spend (debit):")
        print(spend_by_cat.head(10).to_string())

def save_clean(df: pd.DataFrame, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nSaved cleaned data -> {out_path} (rows: {len(df):,})")

def main():
    print("=== DATA CLEANING: START ===")
    df = load_csv(RAW_PATH)
    inspect_df(df)
    df = convert_types(df)
    df = handle_missing(df)
    df = clean_description_text(df)
    basic_eda(df)
    save_clean(df, CLEAN_PATH)
    print("=== DATA CLEANING: DONE ===")

if __name__ == "__main__":
    main()
