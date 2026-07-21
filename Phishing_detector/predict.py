#!/usr/bin/env python3
"""
predict.py
===========
Classify a single new email as Phishing or Safe using the trained model.

Usage:
    python3 predict.py --subject "Your account is suspended" \\
                        --body "Click here to verify: http://192.168.1.5/login" \\
                        --sender "security@paypal-verify.com"

    # or interactively:
    python3 predict.py --interactive
"""

import argparse

import joblib
import pandas as pd

from features import build_feature_frame, NUMERIC_FEATURE_NAMES


def classify(pipeline, subject, body, sender):
    df = pd.DataFrame([{"subject": subject, "body": body, "sender": sender}])
    df["text"] = df["subject"].fillna("") + " " + df["body"].fillna("")
    feat_df = build_feature_frame(df[["subject", "body", "sender"]])
    X = pd.concat([df[["text"]].reset_index(drop=True),
                   feat_df.reset_index(drop=True)], axis=1)

    pred = pipeline.predict(X)[0]
    proba = None
    if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
        classes = pipeline.named_steps["classifier"].classes_
        probs = pipeline.predict_proba(X)[0]
        proba = dict(zip(classes, probs))
    return pred, proba


def main():
    parser = argparse.ArgumentParser(description="Classify an email as Phishing or Safe")
    parser.add_argument("--model", default="phishing_model.joblib")
    parser.add_argument("--subject", default="")
    parser.add_argument("--body", default="")
    parser.add_argument("--sender", default="")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    pipeline = joblib.load(args.model)

    if args.interactive:
        print("Enter email details (Ctrl+C to quit).\n")
        subject = input("Subject: ")
        sender = input("Sender email: ")
        print("Body (end with a blank line):")
        lines = []
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        body = "\n".join(lines)
    else:
        subject, sender, body = args.subject, args.sender, args.body

    pred, proba = classify(pipeline, subject, body, sender)

    label = "🚨 PHISHING" if pred == "phishing" else "✅ SAFE"
    print(f"\nResult: {label}")
    if proba:
        for cls, p in sorted(proba.items(), key=lambda x: -x[1]):
            print(f"  {cls:<10}: {p*100:.1f}%")


if __name__ == "__main__":
    main()
