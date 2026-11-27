"""
Look inside the trained TF-IDF + logistic regression model.

Loads models/tfidf_lr/vectorizer.joblib and model.joblib (written by
src/train_tfidf_lr.py), names every feature with its block prefix
(claim:, evid:, diff:, both:) and lists, per class, the features with the
largest positive weights.

Output: results/metrics/tfidf_lr_top_features.csv  (class, rank, feature, weight)

Run from the project root (after python src/train_tfidf_lr.py):
    python src/inspect_tfidf_lr.py
"""

import os

import joblib
import pandas as pd

from evaluate import LABELS
from features import pair_feature_names

MODEL_DIR = "models/tfidf_lr"
OUT_PATH = "results/metrics/tfidf_lr_top_features.csv"
TOP_K = 20


def main():
    vectorizer = joblib.load(os.path.join(MODEL_DIR, "vectorizer.joblib"))
    model = joblib.load(os.path.join(MODEL_DIR, "model.joblib"))

    names = pair_feature_names(vectorizer)
    # model.coef_ has one row of weights per class, rows in model.classes_ order.
    assert len(names) == model.coef_.shape[1], "feature names do not match the model"

    rows = []
    for label in LABELS:
        weights = model.coef_[list(model.classes_).index(label)]
        top = pd.Series(weights, index=names).sort_values(ascending=False).head(TOP_K)

        print(f"\n=== {label}: top {TOP_K} features (largest positive weights) ===")
        for rank, (feature, weight) in enumerate(top.items(), start=1):
            print(f"{rank:3d}  {weight:7.3f}  {feature}")
            rows.append({"class": label, "rank": rank, "feature": feature, "weight": weight})

    # How many of the top features per class come from each block?
    table = pd.DataFrame(rows)
    table["block"] = table["feature"].str.split(":").str[0]
    print(f"\ntop-{TOP_K} features per block:")
    print(pd.crosstab(table["class"], table["block"]).reindex(LABELS).to_string())

    table.drop(columns="block").to_csv(OUT_PATH, index=False)
    print(f"\nsaved {OUT_PATH}")


if __name__ == "__main__":
    main()
