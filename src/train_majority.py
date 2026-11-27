"""
Majority-class baseline.

Settings are read from configs/majority.yaml (a copy is saved next to the results).

Fits DummyClassifier(strategy="most_frequent") on the TRAIN labels only, then
predicts val and dev. Every pair gets the most frequent train label, and the
probabilities p_sup / p_nei / p_ref are the class proportions in train.

Outputs: results/predictions/majority_val.csv
         results/predictions/majority_dev.csv
Then evaluates majority_val.csv only (dev is looked at only at the end of the project).

Run from the project root:
    python src/train_majority.py
"""

import os
import shutil

import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier

from evaluate import LABELS, evaluate_file

CONFIG_PATH = "configs/majority.yaml"
DATA_DIR = "data/processed"
PRED_DIR = "results/predictions"
METRICS_DIR = "results/metrics"

# Maps each label to its probability column in the shared output format.
PROB_COLUMNS = {"SUPPORT": "p_sup", "NEI": "p_nei", "CONTRADICT": "p_ref"}


def load_csv(path):
    """Read a pairs CSV (empty cells stay "" instead of NaN)."""
    return pd.read_csv(path, keep_default_na=False)


def make_predictions(clf, df):
    """Return a DataFrame in the shared predictions format for one split."""
    # The baseline ignores the text; X only needs the right number of rows.
    X = [[0]] * len(df)

    out = pd.DataFrame({
        "pair_id": df["pair_id"],
        "group_id": df["group_id"],
        "variant_type": "original",
        "gold": df["label"],
        "pred": clf.predict(X),
    })
    # Probabilities = class proportions in train (clf.class_prior_).
    # Note: with strategy="most_frequent", clf.predict_proba() would give 1.0 for the
    # majority class and 0.0 otherwise, so we use class_prior_ directly.
    # classes_ is in alphabetical order, so we match each label to its column by name.
    for label, prior in zip(clf.classes_, clf.class_prior_):
        out[PROB_COLUMNS[label]] = prior
    return out[["pair_id", "group_id", "variant_type", "gold", "pred", "p_sup", "p_nei", "p_ref"]]


def main():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)
    print(f"config: {config}")
    # The label order must match the one used by evaluate.py.
    assert config["labels"] == LABELS, f"label order {config['labels']} != {LABELS}"
    name = config["model_name"]

    train = load_csv(config["train_file"])
    val = load_csv(os.path.join(DATA_DIR, "pairs_val.csv"))
    dev = load_csv(os.path.join(DATA_DIR, "pairs_dev.csv"))

    # Fit on train labels only.
    clf = DummyClassifier(strategy=config["strategy"])
    clf.fit([[0]] * len(train), train["label"])
    priors = {label: round(float(p), 3) for label, p in zip(clf.classes_, clf.class_prior_)}
    print(f"train class proportions: {priors}")
    print(f"majority class: {clf.predict([[0]])[0]}")

    os.makedirs(PRED_DIR, exist_ok=True)
    for split_name, df in [("val", val), ("dev", dev)]:
        preds = make_predictions(clf, df)
        out_path = os.path.join(PRED_DIR, f"{name}_{split_name}.csv")
        preds.to_csv(out_path, index=False)
        print(f"saved {out_path} ({len(preds)} rows)")

    # Save a copy of the config next to the results.
    os.makedirs(METRICS_DIR, exist_ok=True)
    config_copy = os.path.join(METRICS_DIR, f"{name}_config.yaml")
    shutil.copy(CONFIG_PATH, config_copy)
    print(f"saved {config_copy}")

    # Evaluate validation only. Dev predictions are saved but not scored yet.
    evaluate_file(os.path.join(PRED_DIR, f"{name}_val.csv"))


if __name__ == "__main__":
    main()
