"""
Transformer cross-encoder for claim verification (DeBERTa NLI).

Modes:
  zero_shot : use the pretrained NLI model as is (no SciFact training).   <- implemented
  fine_tune : train on pairs_train.csv, pick on val, seeds 1, 2, 3.        <- next step

Input to the model is one sequence: [CLS] evidence [SEP] claim [SEP]
(premise = evidence, hypothesis = claim). Only the evidence is truncated.

zero_shot does:
  1. Load tokenizer + model, map NLI label names to our labels (by name).
  2. Sanity check on 3 day-1 examples -> results/metrics/<model_name>_sanity.csv
  3. Count pairs longer than max_length per split -> results/metrics/deberta_truncation.csv
  4. Predict val and dev -> results/predictions/<model_name>_{val,dev}.csv
  5. Save a config copy, evaluate val only (dev is not scored).
  6. Print the val comparison table for all models with results/metrics/*_val.json.

Run from the project root:
    python src/train_transformer.py --mode zero_shot --config configs/deberta_zeroshot.yaml
"""

import argparse
import glob
import os
import shutil
import time

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evaluate import LABELS, evaluate_file
from train_sbert_lr import comparison_table
from train_tfidf_lr import PROB_COLUMNS, load_csv

PRED_DIR = "results/predictions"
METRICS_DIR = "results/metrics"


# ---------------------------------------------------------------- shared helpers

def pick_device(wanted):
    """Use MPS (Apple GPU) if asked for and available, otherwise CPU."""
    if wanted == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_label_mapping(model, label_map):
    """
    Return a list: model output index -> our label, built from the label NAMES
    in model.config.id2label. Stops if a name is not entailment/neutral/contradiction.
    """
    id2label = model.config.id2label
    print(f"model.config.id2label: {id2label}")
    mapping = []
    for i in range(len(id2label)):
        name = id2label[i].lower()
        if name not in label_map:
            raise ValueError(f"unexpected NLI label name '{id2label[i]}' at index {i}; "
                             f"expected one of {list(label_map)}")
        mapping.append(label_map[name])
    assert sorted(mapping) == sorted(LABELS), f"mapping does not cover our labels: {mapping}"
    print("index -> our label: " + ", ".join(f"{i}:{lab}" for i, lab in enumerate(mapping)))
    return mapping


def truncation_report(tokenizer, splits, max_length):
    """
    Per split: % of pairs whose full (evidence, claim) input is longer than max_length
    tokens, i.e. pairs where the end of the abstract is cut off.
    """
    rows = []
    for split_name, df in splits.items():
        # No truncation here: we want the true length (special tokens included).
        enc = tokenizer(list(df["evidence"]), list(df["claim"]), truncation=False)
        lengths = np.array([len(ids) for ids in enc["input_ids"]])
        n_long = int((lengths > max_length).sum())
        pct = 100 * n_long / len(lengths)
        print(f"{split_name:5s} pairs: {len(lengths)}, longer than {max_length} tokens: "
              f"{n_long} ({pct:.1f}%), median length {int(np.median(lengths))}")
        rows.append({"split": split_name, "n_pairs": len(lengths), "max_length": max_length,
                     "n_truncated": n_long, "pct_truncated": round(pct, 1),
                     "median_tokens": int(np.median(lengths))})
    return pd.DataFrame(rows)


@torch.no_grad()
def predict_proba(model, tokenizer, evidence, claims, mapping, cfg, device):
    """
    Return an (n, 3) array of probabilities in OUR label order (SUPPORT, NEI, CONTRADICT).
    """
    model.eval()
    # Column in the model output for each of our labels, e.g. SUPPORT -> index of entailment.
    our_order = [mapping.index(label) for label in LABELS]
    probs = []
    bs = cfg["inference"]["batch_size"]
    for start in range(0, len(claims), bs):
        batch = tokenizer(
            list(evidence[start:start + bs]),     # premise  (first)  -> may be truncated
            list(claims[start:start + bs]),       # hypothesis (second) -> kept whole
            truncation=cfg["tokenizer"]["truncation"],
            max_length=cfg["tokenizer"]["max_length"],
            padding=True,                         # pad to the longest pair in this batch
            return_tensors="pt",
        ).to(device)
        logits = model(**batch).logits
        p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        probs.append(p[:, our_order])
    return np.vstack(probs)


def to_prediction_frame(df, probs):
    """Shared predictions format; pred = argmax of the probabilities."""
    out = pd.DataFrame({
        "pair_id": df["pair_id"].values,
        "group_id": df["group_id"].values,
        "variant_type": "original",
        "gold": df["label"].values,
        "pred": [LABELS[i] for i in probs.argmax(axis=1)],
    })
    for i, label in enumerate(LABELS):
        out[PROB_COLUMNS[label]] = probs[:, i]
    return out


# ---------------------------------------------------------------- modes

def run_zero_shot(config, config_path):
    name = config["model_name"]
    device = pick_device(config["inference"]["device"])

    tokenizer = AutoTokenizer.from_pretrained(config["hf_model"])
    model = AutoModelForSequenceClassification.from_pretrained(config["hf_model"]).to(device)
    print(f"loaded {config['hf_model']} on {device}")
    mapping = build_label_mapping(model, config["label_map"])

    splits = {
        "train": load_csv(config["data"]["train_file"]),
        "val": load_csv(config["data"]["val_file"]),
        "dev": load_csv(config["data"]["dev_file"]),
    }

    # 1. Sanity check on the day-1 examples (zero-shot, so looking at train is fine).
    print("\n=== sanity check (day-1 examples) ===")
    both = pd.concat([splits["train"], splits["val"]])
    sanity = both.set_index("pair_id").loc[config["sanity_pair_ids"]].reset_index()
    p = predict_proba(model, tokenizer, sanity["evidence"].values, sanity["claim"].values,
                      mapping, config, device)
    for (_, row), probs in zip(sanity.iterrows(), p):
        print(f"\n{row['pair_id']} ({row['split']})  claim: {row['claim']}")
        print(f"  gold {row['label']:<10}  pred {LABELS[probs.argmax()]:<10}  "
              + "  ".join(f"{PROB_COLUMNS[l]}={probs[i]:.3f}" for i, l in enumerate(LABELS)))
    # Save it too, so reports can cite these numbers from results/.
    os.makedirs(METRICS_DIR, exist_ok=True)
    sanity_out = to_prediction_frame(sanity, p)
    sanity_out.insert(1, "claim", sanity["claim"].values)
    sanity_path = os.path.join(METRICS_DIR, f"{name}_sanity.csv")
    sanity_out.to_csv(sanity_path, index=False)
    print(f"\nsaved {sanity_path}")

    # 2. Truncation report.
    print(f"\n=== truncation at {config['tokenizer']['max_length']} tokens ===")
    os.makedirs(METRICS_DIR, exist_ok=True)
    trunc_path = os.path.join(METRICS_DIR, "deberta_truncation.csv")
    truncation_report(tokenizer, splits, config["tokenizer"]["max_length"]).to_csv(
        trunc_path, index=False)
    print(f"saved {trunc_path}")

    # 3. Predict val and dev (dev predictions are saved, not scored).
    os.makedirs(PRED_DIR, exist_ok=True)
    print("\n=== inference ===")
    for split_name in ["val", "dev"]:
        df = splits[split_name]
        t0 = time.time()
        probs = predict_proba(model, tokenizer, df["evidence"].values, df["claim"].values,
                              mapping, config, device)
        secs = time.time() - t0
        out_path = os.path.join(PRED_DIR, f"{name}_{split_name}.csv")
        to_prediction_frame(df, probs).to_csv(out_path, index=False)
        print(f"{split_name}: {len(df)} pairs in {secs:.1f} s "
              f"({1000 * secs / len(df):.0f} ms/pair) -> saved {out_path}")

    # 4. Config copy next to the results.
    config_copy = os.path.join(METRICS_DIR, f"{name}_config.yaml")
    shutil.copy(config_path, config_copy)
    print(f"saved {config_copy}")

    # 5. Evaluate val only.
    evaluate_file(os.path.join(PRED_DIR, f"{name}_val.csv"))


def run_fine_tune(config, config_path):
    raise NotImplementedError("fine_tune mode is the next step (6B)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=["zero_shot", "fine_tune"])
    parser.add_argument("--config", default="configs/deberta_zeroshot.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    assert config["labels"] == LABELS, f"label order {config['labels']} != {LABELS}"

    if args.mode == "zero_shot":
        run_zero_shot(config, args.config)
    else:
        run_fine_tune(config, args.config)

    # Val comparison table for every model that has a *_val.json.
    names = sorted(os.path.basename(p)[:-len("_val.json")]
                   for p in glob.glob(os.path.join(METRICS_DIR, "*_val.json")))
    table = comparison_table(names).sort_values("macro_f1", ascending=False)
    print("\n=== val comparison (from results/metrics/*_val.json) ===")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
