"""
Summarize the fine-tuned DeBERTa runs over seeds (val only; dev is never scored).

For deberta_ft and deberta_ft_claim_only:
  - per seed: val accuracy, macro-F1, per-class F1 (from <name>_seed<s>_val.json)
    and the selected (best) epoch (from <name>_seed<s>_train_log.csv)
  - mean and standard deviation over seeds (sample std, ddof=1)
  -> results/metrics/deberta_ft_seed_summary.csv

Then prints
  1. one val comparison table for all models (fine-tuned DeBERTa as mean ± std), and
  2. the evidence gain (full minus claim-only macro-F1) per representation.

Run from the project root:
    python src/summarize_seeds.py
"""

import json
import os

import pandas as pd
import yaml

from evaluate import LABELS, comparison_table

METRICS_DIR = "results/metrics"
# Fine-tuned models: model_name -> config (the config lists the seeds that were run).
FINETUNED = {
    "deberta_ft": "configs/deberta_finetune.yaml",
    "deberta_ft_claim_only": "configs/deberta_finetune_claim_only.yaml",
}
# Single-run models, in the order they were built.
SINGLE_RUN = ["majority", "tfidf_lr", "tfidf_claim_only",
              "sbert_mpnet", "sbert_mpnet_claim_only",
              "sbert_pubmedbert", "sbert_pubmedbert_claim_only", "deberta_zeroshot"]
SCORE_COLUMNS = ["accuracy", "macro_f1"] + [f"f1_{label}" for label in LABELS]


def seed_rows(model_name, seeds):
    """One row per seed: val scores + best epoch."""
    rows = []
    for seed in seeds:
        run = f"{model_name}_seed{seed}"
        with open(os.path.join(METRICS_DIR, f"{run}_val.json")) as f:
            m = json.load(f)
        log = pd.read_csv(os.path.join(METRICS_DIR, f"{run}_train_log.csv"))
        selected = log[log["selected"]]
        assert len(selected) == 1, f"{run}: expected one selected epoch, got {len(selected)}"
        row = {"model": model_name, "seed": str(seed),
               "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
        for label in LABELS:
            row[f"f1_{label}"] = m["per_class"][label]["f1"]
        row["best_epoch"] = int(selected["epoch"].iloc[0])
        rows.append(row)
    return rows


def summarize(model_name, seeds):
    """Per-seed rows followed by a 'mean' and a 'std' row (sample std over seeds)."""
    per_seed = pd.DataFrame(seed_rows(model_name, seeds))
    mean = {"model": model_name, "seed": "mean", **per_seed[SCORE_COLUMNS].mean().to_dict()}
    std = {"model": model_name, "seed": "std", **per_seed[SCORE_COLUMNS].std(ddof=1).to_dict()}
    return pd.concat([per_seed, pd.DataFrame([mean, std])], ignore_index=True)


def main():
    parts = []
    for model_name, config_path in FINETUNED.items():
        with open(config_path) as f:
            config = yaml.safe_load(f)
        assert config["model_name"] == model_name, (config_path, config["model_name"])
        parts.append(summarize(model_name, config["seeds"]))
    summary = pd.concat(parts, ignore_index=True)
    summary["best_epoch"] = summary["best_epoch"].astype("Int64")   # empty for mean/std rows

    out_path = os.path.join(METRICS_DIR, "deberta_ft_seed_summary.csv")
    summary.to_csv(out_path, index=False)
    print("=== fine-tuned DeBERTa, val, per seed ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"saved {out_path}")

    # 1. Comparison table: single runs as is, fine-tuned models as mean ± std.
    fmt = lambda x: f"{x:.3f}"
    table = comparison_table(SINGLE_RUN, METRICS_DIR)
    table = table.assign(**{c: table[c].map(fmt) for c in table.columns if c != "model"})
    for model_name in FINETUNED:
        stats = summary[summary["model"] == model_name].set_index("seed")
        row = {"model": f"{model_name} (3 seeds)"}
        for c in ["macro_f1"] + [f"f1_{label}" for label in LABELS]:
            row[c] = f"{stats.loc['mean', c]:.3f} ± {stats.loc['std', c]:.3f}"
        table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    print("\n=== val comparison (macro-F1 and per-class F1) ===")
    print(table.to_string(index=False))

    # 2. Evidence gain = full minus claim-only macro-F1 (fine-tuned: means over seeds).
    single = comparison_table(SINGLE_RUN, METRICS_DIR).set_index("model")["macro_f1"]
    ft_mean = summary[summary["seed"] == "mean"].set_index("model")["macro_f1"]
    gain_pairs = [
        ("TF-IDF", single["tfidf_lr"], single["tfidf_claim_only"]),
        ("mpnet", single["sbert_mpnet"], single["sbert_mpnet_claim_only"]),
        ("PubMedBERT", single["sbert_pubmedbert"], single["sbert_pubmedbert_claim_only"]),
        ("DeBERTa fine-tuned (mean of 3 seeds)", ft_mean["deberta_ft"],
         ft_mean["deberta_ft_claim_only"]),
    ]
    gains = pd.DataFrame([{"representation": name, "full": f"{full:.3f}",
                           "claim_only": f"{claim:.3f}", "gain": f"{full - claim:+.3f}"}
                          for name, full, claim in gain_pairs])
    print("\n=== evidence gain (val macro-F1, full minus claim-only) ===")
    print(gains.to_string(index=False))


if __name__ == "__main__":
    main()
