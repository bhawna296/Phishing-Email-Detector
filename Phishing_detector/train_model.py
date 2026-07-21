#!/usr/bin/env python3
"""
train_model.py
================
Trains a phishing-vs-legit email classifier combining:
  - TF-IDF features from the email text (subject + body)
  - Hand-engineered numeric features (URL structure, urgency keywords,
    sender-domain heuristics — see features.py)

Prints accuracy, a full classification report, and a confusion matrix,
and saves the confusion matrix as a PNG plus the trained model as a
.joblib file for reuse in predict.py.

Usage:
    python3 train_model.py
    python3 train_model.py --data emails.csv --model logreg
"""

import argparse

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay,
                              precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import build_feature_frame, NUMERIC_FEATURE_NAMES


def load_data(path):
    df = pd.read_csv(path)
    df["text"] = df["subject"].fillna("") + " " + df["body"].fillna("")
    return df


def build_pipeline(model_name="logreg"):
    """
    ColumnTransformer combines:
      - TF-IDF over the 'text' column
      - the pre-computed numeric feature columns (passed through as-is)
    """
    text_transformer = TfidfVectorizer(
        max_features=3000, stop_words="english", ngram_range=(1, 2)
    )

    # IMPORTANT: numeric features (e.g. text_length ~ hundreds) must be
    # scaled, otherwise they dwarf the TF-IDF weights (which live in a
    # 0-1 range) and the model effectively ignores everything except
    # raw text length. StandardScaler puts everything on a comparable
    # footing so both feature families actually contribute.
    preprocessor = ColumnTransformer(
        transformers=[
            ("tfidf", text_transformer, "text"),
            ("numeric", StandardScaler(), NUMERIC_FEATURE_NAMES),
        ]
    )

    if model_name == "randomforest":
        clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    else:
        clf = LogisticRegression(max_iter=1000, random_state=42)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])
    return pipeline


def main():
    parser = argparse.ArgumentParser(description="Train phishing email classifier")
    parser.add_argument("--data", default="emails.csv", help="Path to labeled email CSV")
    parser.add_argument("--model", default="logreg", choices=["logreg", "randomforest"],
                         help="Which classifier to train")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--out", default="phishing_model.joblib",
                         help="Where to save the trained pipeline")
    args = parser.parse_args()

    print(f"[*] Loading data from {args.data} ...")
    df = load_data(args.data)
    print(f"[*] {len(df)} emails loaded "
          f"({(df['label'] == 'phishing').sum()} phishing / "
          f"{(df['label'] == 'legit').sum()} legit)")

    print("[*] Extracting engineered features (URL structure, keywords, sender)...")
    feat_df = build_feature_frame(df[["subject", "body", "sender"]])
    full_df = pd.concat([df[["text", "label"]].reset_index(drop=True),
                          feat_df.reset_index(drop=True)], axis=1)

    X = full_df.drop(columns=["label"])
    y = full_df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    print(f"[*] Training {args.model} on {len(X_train)} emails "
          f"(testing on {len(X_test)})...")
    pipeline = build_pipeline(args.model)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    labels = sorted(y.unique())
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, average=None
    )

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Accuracy: {acc:.4f} ({acc*100:.2f}%)\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred, labels=labels))

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(f"           {'  '.join(f'{l:>10}' for l in labels)}")
    for label, row in zip(labels, cm):
        print(f"{label:>10} {'  '.join(f'{v:>10}' for v in row)}")

    # Save confusion matrix plot
    fig, ax = plt.subplots(figsize=(5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix ({args.model})\nAccuracy: {acc*100:.2f}%")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("\n[*] Confusion matrix plot saved to confusion_matrix.png")

    joblib.dump(pipeline, args.out)
    print(f"[*] Trained model saved to {args.out}")

    # Show which engineered features mattered most (logreg only, for interpretability)
    if args.model == "logreg":
        clf = pipeline.named_steps["classifier"]
        tfidf_names = pipeline.named_steps["preprocessor"].named_transformers_["tfidf"].get_feature_names_out()
        all_names = list(tfidf_names) + NUMERIC_FEATURE_NAMES
        coefs = clf.coef_[0]
        top_idx = coefs.argsort()[-10:][::-1]
        print("\nTop features pushing toward 'phishing' classification:")
        for i in top_idx:
            print(f"  {all_names[i]:<25} weight={coefs[i]:.3f}")


if __name__ == "__main__":
    main()
