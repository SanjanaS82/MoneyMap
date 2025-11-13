"""

- Loads: artifacts/features.npz  (sparse feature matrix)
         artifacts/metadata.csv  (TransactionID, Category)
- Trains two baseline classifiers (MultinomialNB, LogisticRegression)
- Evaluates on a held-out test set
- Saves the best model and LabelEncoder to artifacts/model_best.joblib and artifacts/label_encoder.joblib

"""

import os
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils import class_weight

# ---------- CONFIG ----------
ARTIFACTS_DIR = "artifacts"
FEATURES_FILE = os.path.join(ARTIFACTS_DIR, "features.npz")
META_FILE = os.path.join(ARTIFACTS_DIR, "metadata.csv")
VECT_FILE = os.path.join(ARTIFACTS_DIR, "tfidf_vectorizer.joblib")

MODEL_OUT = os.path.join(ARTIFACTS_DIR, "model_best.joblib")
LABEL_ENCODER_OUT = os.path.join(ARTIFACTS_DIR, "label_encoder.joblib")
# ----------------------------

def load_artifacts(features_path=FEATURES_FILE, meta_path=META_FILE):
    if not os.path.exists(features_path) or not os.path.exists(meta_path):
        raise FileNotFoundError("Missing artifacts. Ensure feature_engineering.py was run.")
    print("Loading feature matrix (sparse) ...")
    X = sparse.load_npz(features_path)
    meta = pd.read_csv(meta_path)
    print(f"Loaded X: {X.shape}, meta: {meta.shape}")
    return X, meta

def prepare_labels(meta_df):
    if "Category" not in meta_df.columns:
        raise ValueError("metadata.csv must contain 'Category' column")
    y_raw = meta_df["Category"].fillna("Unknown").astype(str).values
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    print(f"Found {len(le.classes_)} classes: {le.classes_.tolist()}")
    return y, le


def train_and_evaluate(X, y, random_state=42):
    # Remove rare classes (less than 2 samples)
    unique, counts = np.unique(y, return_counts=True)
    rare_classes = unique[counts < 2]
    if len(rare_classes) > 0:
        print(f"Dropping {len(rare_classes)} rare class(es): {rare_classes.tolist()}")
        mask = np.isin(y, rare_classes, invert=True)
        X = X[mask]
        y = y[mask]

    try:
        from collections import Counter
        print("Class distribution after filtering:", Counter(y))
    except Exception:
        # fallback for very large sparse sets
        unique2, counts2 = np.unique(y, return_counts=True)
        print(dict(zip(unique2.tolist(), counts2.tolist())))

    # removed stratify here
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    results = {}

    # 1) MultinomialNB (fast baseline). Works for sparse TF-IDF-like inputs.
    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    y_pred_nb = nb.predict(X_test)
    acc_nb = accuracy_score(y_test, y_pred_nb)
    results["MultinomialNB"] = {
        "model": nb,
        "accuracy": acc_nb,
        "report": classification_report(y_test, y_pred_nb, zero_division=0),
        "confusion": confusion_matrix(y_test, y_pred_nb)
    }
    print(f"\nMultinomialNB accuracy: {acc_nb:.4f}")

    # 2) Logistic Regression (regularized, supports sparse). Use class_weight to handle imbalance.
    # compute class weights (safer when classes are imbalanced)
    cw = "balanced"
    lr = LogisticRegression(
        solver="saga",       # sparse-friendly & supports L1/L2
        max_iter=200,
        class_weight=cw,
        multi_class="multinomial",
        random_state=random_state,
        n_jobs=-1
    )
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    acc_lr = accuracy_score(y_test, y_pred_lr)
    results["LogisticRegression"] = {
        "model": lr,
        "accuracy": acc_lr,
        "report": classification_report(y_test, y_pred_lr, zero_division=0),
        "confusion": confusion_matrix(y_test, y_pred_lr)
    }
    print(f"\nLogisticRegression accuracy: {acc_lr:.4f}")

    return results

def choose_best_model(results):
    # Choose by highest accuracy (simple). You can change to F1-macro etc.
    best_name = max(results.keys(), key=lambda k: results[k]["accuracy"])
    print(f"\nBest model: {best_name} (acc={results[best_name]['accuracy']:.4f})")
    return results[best_name]["model"], best_name

def save_model_and_encoder(model, label_encoder, model_path=MODEL_OUT, le_path=LABEL_ENCODER_OUT):
    joblib.dump(model, model_path)
    joblib.dump(label_encoder, le_path)
    print(f"Saved model -> {model_path}")
    print(f"Saved label encoder -> {le_path}")

def print_detailed_results(results, label_encoder):
    for name, res in results.items():
        print("\n" + "="*50)
        print(f"Model: {name}")
        print(f"Accuracy: {res['accuracy']:.4f}")
        print("Classification report:")
        print(res["report"])
        print("Confusion matrix:")
        print(res["confusion"])

        # Show a small mapping of label indices -> class names
        classes = label_encoder.classes_
        print("Class index mapping (sample):")
        print({i: cls for i, cls in enumerate(classes)})

def main():
    X, meta = load_artifacts()
    y, le = prepare_labels(meta)
    results = train_and_evaluate(X, y)
    print_detailed_results(results, le)
    best_model, best_name = choose_best_model(results)
    save_model_and_encoder(best_model, le)
    print("\nModel training complete. You can now use artifacts/model_best.joblib in your app.")

if __name__ == "__main__":
    main()
