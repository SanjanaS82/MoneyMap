# src/infer_example.py
import joblib
import numpy as np
from scipy import sparse

# load artifacts
vect = joblib.load("artifacts/tfidf_vectorizer.joblib")
model = joblib.load("artifacts/model_best.joblib")
le = joblib.load("artifacts/label_encoder.joblib")

# Example input
desc = "Swiggy order 3421 - food delivery"
amount = 320.0
is_credit = 0  # 0=debit, 1=credit

# cleaning function (must match Day1)
import re
def clean_text(s):
    s = str(s).lower()
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

desc_clean = clean_text(desc)
X_text = vect.transform([desc_clean])  # sparse (1, vocab_size)

# Build approximate extras (replace these with real transforms later)
# Here we create placeholders with the number of extra columns you used at training.
# We'll inspect what the model expects:
n_expected = getattr(model, "n_features_in_", None)
if n_expected is None:
    # fallback: many linear models expose coef_.shape
    try:
        n_expected = model.coef_.shape[1]
    except Exception:
        raise RuntimeError("Cannot determine model input feature size.")

print("Model expects feature count:", n_expected)
n_text = X_text.shape[1]
print("Text features:", n_text)

# Create zeros for the rest (n_expected - n_text)
rest = n_expected - n_text
if rest < 0:
    raise ValueError(f"Model expects fewer features ({n_expected}) than TF-IDF gives ({n_text}).")

# For now we set zeros for other engineered features
X_rest = sparse.csr_matrix(np.zeros((1, rest)))
X_input = sparse.hstack([X_text, X_rest], format='csr')

pred_idx = model.predict(X_input)[0]
pred_label = le.inverse_transform([pred_idx])[0]
print("Predicted category:", pred_label)
