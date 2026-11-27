"""
Claim-only ablation for TF-IDF + logistic regression.

Same vectorizer fit as src/train_tfidf_lr.py (train texts only), but the model
sees ONLY the claim vector c, never the evidence. If this scores close to the
full model, the full model relies mostly on claim wording (a shortcut).

Also reports, per label in train, how many claims contain a negation cue.

Outputs: results/metrics/tfidf_claim_only_c_search.csv
         results/metrics/tfidf_claim_only_negation_cues.csv
         results/predictions/tfidf_claim_only_val.csv / _dev.csv
         results/metrics/tfidf_claim_only_config.yaml
Evaluates val only.

Run from the project root:
    python src/train_tfidf_claim_only.py
"""

import os
import re
import shutil

import yaml

from evaluate import LABELS, evaluate_file
from features import claim_features, fit_tfidf_vectorizer
from train_tfidf_lr import load_csv, make_predictions, run_c_search

CONFIG_PATH = "configs/tfidf_claim_only.yaml"
PRED_DIR = "results/predictions"
METRICS_DIR = "results/metrics"


def has_negation_cue(text, cues):
    """True if any cue appears as a whole word (lowercased) in text."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    return bool(words & set(cues))


def negation_cue_table(train, cues):
    """
    Per label: number of train claims and % containing at least one cue.
    A claim is counted once per label (a claim with two SUPPORT pairs counts once).
    """
    claims = train.drop_duplicates(["claim_id", "label"]).copy()
    claims["has_cue"] = claims["claim"].apply(lambda t: has_negation_cue(t, cues))
    table = claims.groupby("label")["has_cue"].agg(n_claims="count", n_with_cue="sum")
    table["pct_with_cue"] = (100 * table["n_with_cue"] / table["n_claims"]).round(1)
    return table.reindex(LABELS).reset_index()


def main():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)
    assert config["labels"] == LABELS, f"label order {config['labels']} != {LABELS}"
    name = config["model_name"]

    train = load_csv(config["data"]["train_file"])
    val = load_csv(config["data"]["val_file"])
    dev = load_csv(config["data"]["dev_file"])

    # Negation cues in train claims (train only; nothing from val/dev).
    cue_table = negation_cue_table(train, config["negation_cues"])
    print("train claims with at least one negation cue, per label:")
    print(cue_table.to_string(index=False))
    os.makedirs(METRICS_DIR, exist_ok=True)
    cue_path = os.path.join(METRICS_DIR, f"{name}_negation_cues.csv")
    cue_table.to_csv(cue_path, index=False)
    print(f"saved {cue_path}\n")

    # Same vectorizer fit as the full model, but claim vector only.
    vectorizer = fit_tfidf_vectorizer(config["tfidf"], train)
    X_train = claim_features(vectorizer, train)
    X_val = claim_features(vectorizer, val)
    X_dev = claim_features(vectorizer, dev)
    print(f"total features : {X_train.shape[1]} (= vocabulary, claim only)")

    # C search on val only.
    search, best_C, best = run_c_search(X_train, train["label"], X_val, val["label"],
                                        config["logreg"])
    search_path = os.path.join(METRICS_DIR, f"{name}_c_search.csv")
    search.to_csv(search_path, index=False)
    print(f"saved {search_path}")

    # Predictions with the best model.
    os.makedirs(PRED_DIR, exist_ok=True)
    for split_name, X, df in [("val", X_val, val), ("dev", X_dev, dev)]:
        out_path = os.path.join(PRED_DIR, f"{name}_{split_name}.csv")
        make_predictions(best, X, df).to_csv(out_path, index=False)
        print(f"saved {out_path} ({len(df)} rows)")

    # Config copy next to the results.
    config_copy = os.path.join(METRICS_DIR, f"{name}_config.yaml")
    shutil.copy(CONFIG_PATH, config_copy)
    print(f"saved {config_copy}")

    # Evaluate val only.
    evaluate_file(os.path.join(PRED_DIR, f"{name}_val.csv"))


if __name__ == "__main__":
    main()
