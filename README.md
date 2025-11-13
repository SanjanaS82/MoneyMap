# MoneyMap — AI Expense Categorizer

Short description: classify transaction descriptions and visualize spending.

## Features
- Text + numeric feature pipeline (TF-IDF + amount bins)
- Model: LogisticRegression / Naive Bayes
- Streamlit frontend for single + batch predictions
- Visual analytics (plotly)

## Run locally
```bash
python -m pip install -r requirements.txt
streamlit run src/app.py
