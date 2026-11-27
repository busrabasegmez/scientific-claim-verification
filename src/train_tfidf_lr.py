"""
TF-IDF + logistic regression.

1. Build TF-IDF pair features (vectorizer fitted on train only).
2. For each C in the grid: train on train, score macro-F1 on val.
3. Keep the C with the best val macro-F1 (dev is never used for choosing).
4. Save predictions for val and dev, the fitted vectorizer + model, and a config copy.
5. Evaluate val only. Dev is scored only at the end of the project.

Run from the project root:
    python src/train_tfidf_lr.py
"""

import os
import shutil

import joblib
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from evaluate import LABELS, evaluate_file
from features import build_tfidf_pair_features

CONFIG_PATH = "configs/tfidf_lr.yaml"
PRED_DIR = "results/predictions"
METRICS_DIR = "results/metrics"
MODEL_DIR = "models/tfidf_lr"

# Maps each label to its probability column in the shared output format.
PROB_COLUMNS = {"SUPPORT": "p_sup", "NEI": "p_nei", "CONTRADICT": "p_ref"}


def load_csv(path):
    """Read a pairs CSV (empty cells stay "" instead of NaN)."""
    return pd.read_csv(path, keep_default_na=False)


def train_logreg(X, y, C, lr_cfg):
    """Fit one logistic regression with the given C."""
    clf = LogisticRegression(
        C=C,
        class_weight=lr_cfg["class_weight"],
        max_iter=lr_cfg["max_iter"],
        random_state=lr_cfg["random_state"],
    )
    clf.fit(X, y)
    return clf


def run_c_search(X_train, y_train, X_val, y_val, lr_cfg):
    """
    Train one model per C in the grid on train and score macro-F1 on val.
    Returns (search table with a "selected" column, best C, best model).
    On a tie, idxmax keeps the first C (= smaller C, simpler model).
    """
    rows = []
    models = {}
    for C in lr_cfg["C_grid"]:
        clf = train_logreg(X_train, y_train, C, lr_cfg)
        val_f1 = f1_score(y_val, clf.predict(X_val), labels=LABELS,
                          average="macro", zero_division=0)
        rows.append({"C": C, "val_macro_f1": val_f1})
        models[C] = clf

    search = pd.DataFrame(rows)
    best_C = search.loc[search["val_macro_f1"].idxmax(), "C"]
    search["selected"] = search["C"] == best_C
    print("\nC search (val macro-F1):")
    print(search.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"best C: {best_C}")
    return search, best_C, models[best_C]


def make_predictions(clf, X, df):
    """Return a DataFrame in the shared predictions format."""
    proba = clf.predict_proba(X)   # columns follow clf.classes_ (alphabetical order)
    out = pd.DataFrame({
        "pair_id": df["pair_id"],
        "group_id": df["group_id"],
        "variant_type": "original",
        "gold": df["label"],
        "pred": clf.predict(X),
    })
    # Put each class probability in its named column (matched by name, not position).
    for i, label in enumerate(clf.classes_):
        out[PROB_COLUMNS[label]] = proba[:, i]
    return out[["pair_id", "group_id", "variant_type", "gold", "pred", "p_sup", "p_nei", "p_ref"]]


def main():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)
    assert config["labels"] == LABELS, f"label order {config['labels']} != {LABELS}"
    name = config["model_name"]
    lr_cfg = config["logreg"]

    train = load_csv(config["data"]["train_file"])
    val = load_csv(config["data"]["val_file"])
    dev = load_csv(config["data"]["dev_file"])
    print(f"pairs: train {len(train)}, val {len(val)}, dev {len(dev)}")

    # 1) Features. The vectorizer only sees train texts.
    vectorizer, X_train, (X_val, X_dev) = build_tfidf_pair_features(
        config["tfidf"], train, [val, dev]
    )

    # 2) + 3) C search: train on train, score on val, keep the best C.
    search, best_C, best = run_c_search(X_train, train["label"], X_val, val["label"], lr_cfg)

    os.makedirs(METRICS_DIR, exist_ok=True)
    search_path = os.path.join(METRICS_DIR, f"{name}_c_search.csv")
    search.to_csv(search_path, index=False)
    print(f"saved {search_path}")

    # 4) Predictions with the best model.
    os.makedirs(PRED_DIR, exist_ok=True)
    for split_name, X, df in [("val", X_val, val), ("dev", X_dev, dev)]:
        out_path = os.path.join(PRED_DIR, f"{name}_{split_name}.csv")
        make_predictions(best, X, df).to_csv(out_path, index=False)
        print(f"saved {out_path} ({len(df)} rows)")

    # Fitted vectorizer + model (models/ is not in git).
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.joblib"))
    joblib.dump(best, os.path.join(MODEL_DIR, "model.joblib"))
    print(f"saved vectorizer and model to {MODEL_DIR}/")

    # Config copy next to the results.
    config_copy = os.path.join(METRICS_DIR, f"{name}_config.yaml")
    shutil.copy(CONFIG_PATH, config_copy)
    print(f"saved {config_copy}")

    # 5) Evaluate val only.
    evaluate_file(os.path.join(PRED_DIR, f"{name}_val.csv"))


if __name__ == "__main__":
    main()
