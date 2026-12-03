"""
Compute metrics from a predictions CSV in the shared format.

Input columns: pair_id, group_id, variant_type, gold, pred, p_sup, p_nei, p_ref
Outputs    : results/metrics/<name>.json      (accuracy, macro-F1, per-class metrics)
             results/figures/<name>_cm.png    (confusion matrix heatmap, counts)
where <name> is the predictions file name without ".csv".

Label order everywhere: SUPPORT, NEI, CONTRADICT.

Run from the project root:
    python src/evaluate.py results/predictions/majority_val.csv
Or import it:
    from evaluate import evaluate_file
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")   # write image files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

LABELS = ["SUPPORT", "NEI", "CONTRADICT"]
METRICS_DIR = "results/metrics"   # default; evaluate_file can write elsewhere via results_dir


def compute_metrics(gold, pred):
    """Return a dict with accuracy, macro-F1, per-class metrics and the confusion matrix."""
    # zero_division=0: a class that is never predicted gets precision 0 (no warning).
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, pred, labels=LABELS, zero_division=0
    )
    per_class = {}
    for i, label in enumerate(LABELS):
        per_class[label] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
    return {
        "n": len(gold),
        "labels": LABELS,
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_f1": float(f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)),
        "per_class": per_class,
        # rows = gold, columns = predicted, both in LABELS order
        "confusion_matrix": confusion_matrix(gold, pred, labels=LABELS).tolist(),
    }


def print_metrics(name, m):
    """Print the metrics as a readable table."""
    print(f"\n=== {name} (n = {m['n']}) ===")
    print(f"accuracy : {m['accuracy']:.3f}")
    print(f"macro-F1 : {m['macro_f1']:.3f}")
    print(f"\n{'label':<12}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for label in LABELS:
        c = m["per_class"][label]
        print(f"{label:<12}{c['precision']:>10.3f}{c['recall']:>10.3f}"
              f"{c['f1']:>10.3f}{c['support']:>10d}")
    print("\nconfusion matrix (rows = gold, columns = predicted):")
    print(pd.DataFrame(m["confusion_matrix"], index=LABELS, columns=LABELS).to_string())


def save_confusion_matrix(name, cm, out_path):
    """Save a heatmap of the confusion matrix counts."""
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix=np.array(cm), display_labels=LABELS).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Gold label")
    ax.set_title(name)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_file(path, results_dir="results"):
    """
    Evaluate one predictions CSV, save JSON + figure under results_dir, print a table.
    Returns the metrics dict.
    """
    name = os.path.splitext(os.path.basename(path))[0]
    df = pd.read_csv(path, keep_default_na=False)

    # Basic checks on the input format.
    required = ["pair_id", "group_id", "variant_type", "gold", "pred", "p_sup", "p_nei", "p_ref"]
    missing = [c for c in required if c not in df.columns]
    assert not missing, f"{path} is missing columns: {missing}"
    unknown = (set(df["gold"]) | set(df["pred"])) - set(LABELS)
    assert not unknown, f"{path} has unknown labels: {unknown}"

    m = compute_metrics(df["gold"], df["pred"])
    m["name"] = name
    m["predictions_file"] = path
    print_metrics(name, m)

    metrics_dir = os.path.join(results_dir, "metrics")
    figures_dir = os.path.join(results_dir, "figures")
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    json_path = os.path.join(metrics_dir, f"{name}.json")
    fig_path = os.path.join(figures_dir, f"{name}_cm.png")
    with open(json_path, "w") as f:
        json.dump(m, f, indent=2)
    save_confusion_matrix(name, m["confusion_matrix"], fig_path)
    print(f"\nsaved {json_path}")
    print(f"saved {fig_path}")
    return m


def comparison_table(names, metrics_dir=METRICS_DIR):
    """Read <name>_val.json for each name and return one table (macro-F1 + per-class F1)."""
    rows = []
    for name in names:
        path = os.path.join(metrics_dir, f"{name}_val.json")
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


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python src/evaluate.py results/predictions/<file>.csv")
        sys.exit(1)
    evaluate_file(sys.argv[1])
