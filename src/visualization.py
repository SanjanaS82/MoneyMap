"""
Purpose:
- Read cleaned transactions file.
- Provide functions to compute analytics (spend by category, monthly trend, top merchants).
- Produce and save interactive Plotly charts (HTML) and static PNGs.
- Expose functions that can be reused by Streamlit app.

"""

from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio
import os
from typing import Tuple

# config
DATA_IN = "data/transactions_cleaned.csv"
VIS_DIR = Path("artifacts/visuals")
VIS_DIR.mkdir(parents=True, exist_ok=True)
pio.templates.default = "plotly_white"  # clean style

# ---------- Data helpers ----------
def load_cleaned(path: str = DATA_IN) -> pd.DataFrame:
    df = pd.read_csv(path)
    # ensure Date is datetime
    if not np.issubdtype(df["Date"].dtype, np.datetime64):
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    # ensure Amount numeric
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce").fillna(0.0)
    return df

# ---------- Analytics ----------
def spend_by_category(df: pd.DataFrame, debit_only: bool = True) -> pd.Series:
    if debit_only and "Type" in df.columns:
        filt = df["Type"].str.lower() == "debit"
        s = df.loc[filt].groupby("Category")["Amount"].sum().sort_values(ascending=False)
    else:
        s = df.groupby("Category")["Amount"].sum().sort_values(ascending=False)
    return s

def monthly_spend(df: pd.DataFrame, freq: str = "M") -> pd.Series:
    # freq "M" monthly, "W" weekly, "Q" quarterly
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df["period"] = df["Date"].dt.to_period(freq)
    s = df[df["Type"].str.lower() == "debit"].groupby("period")["Amount"].sum().sort_index()
    s.index = s.index.to_timestamp()  # convert to Timestamp for plotting
    return s

def top_merchants(df: pd.DataFrame, top_n: int = 10) -> pd.Series:
    if "desc_clean" in df.columns:
        s = df["desc_clean"].value_counts().head(top_n)
    else:
        s = df["Description"].value_counts().head(top_n)
    return s

def category_share_df(df: pd.DataFrame) -> pd.DataFrame:
    s = spend_by_category(df)
    return s.reset_index().rename(columns={"index":"Category","Amount":"Total"})

# ---------- Plotting helpers (Plotly) ----------
def plot_pie_spend_by_category(df: pd.DataFrame, save_html: bool = True) -> Tuple[px.pie, str]:
    d = category_share_df(df)
    fig = px.pie(d, names="Category", values="Total",
                 title="Spending by Category (debit only)",
                 hole=0.35)
    fig.update_traces(textposition='inside', textinfo='percent+label')
    out = VIS_DIR / "spend_by_category.html"
    if save_html:
        pio.write_html(fig, out, include_plotlyjs='cdn')
        # also save static png
        try:
            pio.write_image(fig, VIS_DIR / "spend_by_category.png", scale=2)
        except Exception:
            # if kaleido not installed, skip png step
            pass
    return fig, str(out)

def plot_monthly_trend(df: pd.DataFrame, freq: str = "M", save_html: bool = True) -> Tuple[px.bar, str]:
    s = monthly_spend(df, freq=freq)
    fig = px.bar(x=s.index, y=s.values, labels={"x":"Month","y":"Total Spend (INR)"},
                 title=f"Monthly Spend Trend ({freq})")
    fig.update_layout(xaxis_tickformat="%b %Y")
    out = VIS_DIR / "monthly_spend.html"
    if save_html:
        pio.write_html(fig, out, include_plotlyjs='cdn')
        try:
            pio.write_image(fig, VIS_DIR / "monthly_spend.png", scale=2)
        except Exception:
            pass
    return fig, str(out)

def plot_top_merchants(df: pd.DataFrame, top_n: int = 10, save_html: bool = True) -> Tuple[px.bar, str]:
    s = top_merchants(df, top_n=top_n)
    fig = px.bar(x=s.values, y=s.index, orientation='h',
                 labels={"x":"Count","y":"Merchant"},
                 title=f"Top {top_n} Merchant Descriptions (frequency)")
    fig.update_layout(yaxis={'categoryorder':'total ascending'})
    out = VIS_DIR / "top_merchants.html"
    if save_html:
        pio.write_html(fig, out, include_plotlyjs='cdn')
        try:
            pio.write_image(fig, VIS_DIR / "top_merchants.png", scale=2)
        except Exception:
            pass
    return fig, str(out)

# ---------- Insights ----------
def top_category_insight(df: pd.DataFrame) -> str:
    s = spend_by_category(df)
    if s.empty:
        return "No spending data available."
    top_cat = s.index[0]
    top_amt = s.iloc[0]
    pct = top_amt / s.sum() * 100
    return f"Top spending category: {top_cat} — ₹{top_amt:,.0f} ({pct:.1f}% of total debit spend)."

def monthly_change_insight(df: pd.DataFrame) -> str:
    s = monthly_spend(df)
    if len(s) < 2:
        return "Not enough monthly data for trend insights."
    last = s.iloc[-1]
    prev = s.iloc[-2]
    change = (last - prev) / prev * 100 if prev != 0 else float('inf')
    sign = "increase" if change > 0 else "decrease"
    return f"Monthly change: {sign} of {abs(change):.1f}% compared to previous month."

# ---------- Main runner (when executed) ----------
def main():
    print("Loading cleaned data...")
    df = load_cleaned()
    print(f"Rows loaded: {len(df)}")

    print("\nGenerating Spend by Category pie...")
    fig1, out1 = plot_pie_spend_by_category(df)
    print("Saved:", out1)

    print("\nGenerating Monthly trend...")
    fig2, out2 = plot_monthly_trend(df)
    print("Saved:", out2)

    print("\nGenerating Top merchants chart...")
    fig3, out3 = plot_top_merchants(df)
    print("Saved:", out3)

    print("\nInsights:")
    print(" -", top_category_insight(df))
    print(" -", monthly_change_insight(df))

if __name__ == "__main__":
    main()


