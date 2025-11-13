# src/debug_predict_probs.py
import joblib, pandas as pd, numpy as np
from scipy import sparse
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

# load artifacts
vect = joblib.load("artifacts/tfidf_vectorizer.joblib")
kb = joblib.load("artifacts/amount_binner.joblib") if Path("artifacts/amount_binner.joblib").exists() else None
model = joblib.load("artifacts/model_best.joblib")
le = joblib.load("artifacts/label_encoder.joblib")
meta = pd.read_csv("artifacts/metadata.csv")
clean = pd.read_csv("data/transactions_cleaned.csv")

# find swiggy rows
mask = clean['desc_clean'].str.contains('swiggy', case=False, na=False)
if mask.sum() == 0:
    print("No 'swiggy' rows found in cleaned data.")
    exit()

row = clean.loc[mask].iloc[0]   # first swiggy row
print("Sample row:")
print(row.to_dict())

# build features exactly like training did earlier
desc = row['desc_clean']
X_text = vect.transform([desc])
# amount bins
if kb is not None:
    X_amt = sparse.csr_matrix(kb.transform([[row['Amount']]]))
else:
    X_amt = sparse.csr_matrix(np.zeros((1,4)))
# is_credit
X_credit = sparse.csr_matrix(np.array([[1 if str(row.get('Type','')).lower()=='credit' else 0]]))
X = sparse.hstack([X_text, X_amt, X_credit], format='csr')

print("Feature vector shape:", X.shape)
# get probs if model supports predict_proba
if hasattr(model, "predict_proba"):
    probs = model.predict_proba(X)[0]
    top_idx = np.argsort(probs)[::-1][:5]
    classes = le.inverse_transform(top_idx)
    print("Top predicted classes with probs:")
    for i,c in enumerate(top_idx):
        print(f"  {le.inverse_transform([c])[0]} : {probs[c]:.4f}")
else:
    pred = model.predict(X)[0]
    print("Model predicted (no probs):", le.inverse_transform([pred])[0])
