"""
Frozen sentence embeddings + logistic regression.

For each embedding model in configs/sbert_lr.yaml:
  - full model : features [u, v, |u-v|, u*v]  -> sbert_<short>_val.csv / _dev.csv
  - claim-only : features u only               -> sbert_<short>_claim_only_val.csv / _dev.csv
Also saves the truncation check to results/metrics/sbert_truncation.csv.
Each uses the same C search on val as TF-IDF + LR (dev is never used for choosing),
saves its C table, and is evaluated on val only.

At the end, prints one val comparison table for all models so far, read from
results/metrics/*.json.

Run from the project root:
    python src/train_sbert_lr.py
"""

import json
import os
import shutil

import pandas as pd
import yaml

from embeddings import embed_split, load_model, pair_features, report_long_texts
from evaluate import LABELS, evaluate_file
from train_tfidf_lr import load_csv, make_predictions, run_c_search

CONFIG_PATH = "configs/sbert_lr.yaml"
PRED_DIR = "results/predictions"
METRICS_DIR = "results/metrics"


def search_predict_evaluate(name, X, splits, lr_cfg):
    """
    C search on val, save C table + val/dev predictions for the best C, evaluate val.
    X: dict split -> feature matrix; splits: dict split -> DataFrame.
    """
    print(f"\n##### {name} ({X['train'].shape[1]} features) #####")
    search, best_C, best = run_c_search(X["train"], splits["train"]["label"],
                                        X["val"], splits["val"]["label"], lr_cfg)
    search_path = os.path.join(METRICS_DIR, f"{name}_c_search.csv")
    search.to_csv(search_path, index=False)
    print(f"saved {search_path}")

    for split_name in ["val", "dev"]:
        out_path = os.path.join(PRED_DIR, f"{name}_{split_name}.csv")
        make_predictions(best, X[split_name], splits[split_name]).to_csv(out_path, index=False)
        print(f"saved {out_path} ({len(splits[split_name])} rows)")

    # Val only. Dev predictions are saved but not scored.
    evaluate_file(os.path.join(PRED_DIR, f"{name}_val.csv"))


def comparison_table(names):
    """Read val metrics JSONs and return one table (macro-F1 + per-class F1)."""
    rows = []
    for name in names:
        path = os.path.join(METRICS_DIR, f"{name}_val.json")
        if not os.path.exists(path):
            print(f"(missing {path}, skipped)")
            continue
        with open(path) as f:
            m = json.load(f)
        row = {"model": name, "macro_f1": m["macro_f1"]}
        for label in LABELS:
            row[f"f1_{label}"] = m["per_class"][label]["f1"]
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)
    assert config["labels"] == LABELS, f"label order {config['labels']} != {LABELS}"

    splits = {
        "train": load_csv(config["data"]["train_file"]),
        "val": load_csv(config["data"]["val_file"]),
        "dev": load_csv(config["data"]["dev_file"]),
    }
    os.makedirs(PRED_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    new_names = []
    truncation_rows = []
    for model_cfg in config["embedding_models"]:
        short = model_cfg["short_name"]
        model = load_model(model_cfg["name"], config["encode"]["device"])
        cache_dir = os.path.join(config["cache_dir"], short)

        # Truncation check: how many unique abstracts are longer than the model reads?
        for split_name, df in splits.items():
            frac = report_long_texts(model, split_name, df.drop_duplicates("doc_id")["evidence"])
            truncation_rows.append({"model": short, "split": split_name,
                                    "max_seq_length": model.max_seq_length,
                                    "pct_evidence_truncated": round(100 * frac, 1)})

        # Claim vectors U and evidence vectors V, one row per pair.
        U, V = {}, {}
        for split_name, df in splits.items():
            U[split_name], V[split_name] = embed_split(model, df, split_name, cache_dir,
                                                       config["encode"])

        # Full model and claim-only variant, same procedure.
        full = {s: pair_features(U[s], V[s]) for s in splits}
        search_predict_evaluate(f"sbert_{short}", full, splits, config["logreg"])
        search_predict_evaluate(f"sbert_{short}_claim_only", U, splits, config["logreg"])
        new_names += [f"sbert_{short}", f"sbert_{short}_claim_only"]

    # Truncation percentages (unique abstracts longer than max_seq_length).
    trunc_path = os.path.join(METRICS_DIR, "sbert_truncation.csv")
    pd.DataFrame(truncation_rows).to_csv(trunc_path, index=False)
    print(f"\nsaved {trunc_path}")

    # Config copy next to the results.
    config_copy = os.path.join(METRICS_DIR, "sbert_lr_config.yaml")
    shutil.copy(CONFIG_PATH, config_copy)
    print(f"\nsaved {config_copy}")

    # One comparison table on val, read from the saved metrics files.
    table = comparison_table(["majority", "tfidf_lr", "tfidf_claim_only"] + new_names)
    print("\n=== val comparison (from results/metrics/*_val.json) ===")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
