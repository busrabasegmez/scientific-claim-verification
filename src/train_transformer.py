"""
Transformer cross-encoder for claim verification (DeBERTa NLI).

Input to the model is one sequence: [CLS] premise [SEP] claim [SEP]
(premise = evidence, or "" for the claim-only variant). Only the premise is truncated.
Our labels are mapped to the model's NLI label ids by NAME (entailment -> SUPPORT, ...).

Modes:
  zero_shot : use the pretrained NLI model as is (no SciFact training).
      1. Sanity check on 3 day-1 examples -> <results>/metrics/<model_name>_sanity.csv
      2. % of pairs longer than max_length per split -> <results>/metrics/deberta_truncation.csv
      3. Predict val and dev -> <results>/predictions/<model_name>_{val,dev}.csv
      4. Config copy; evaluate val only (dev is not scored).

  fine_tune : train on pairs_train.csv with one seed, evaluate val macro-F1 after every
      epoch, keep the best epoch (load_best_model_at_end). Then
      1. Predict val and dev with the best model
         -> <results>/predictions/<model_name>_seed<seed>_{val,dev}.csv
      2. Per-epoch log (train loss, val loss, val macro-F1)
         -> <results>/metrics/<model_name>_seed<seed>_train_log.csv
      3. Config copy + run info (versions, device, best epoch, time); evaluate val only.
      Checkpoints go to <output_dir>/<model_name>_seed<seed>/.

  Both modes end with the val comparison table of all <results>/metrics/*_val.json.

Run from the project root:
    python src/train_transformer.py --mode zero_shot --config configs/deberta_zeroshot.yaml
    python src/train_transformer.py --mode fine_tune --config configs/deberta_finetune.yaml --seed 1
Quick check that the fine-tuning code runs (tiny data, 2 steps, temporary folder):
    python src/train_transformer.py --mode fine_tune --config configs/deberta_finetune.yaml --seed 1 --smoke_test
"""

import argparse
import glob
import json
import os
import platform
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
import torch
import transformers
import yaml
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from evaluate import LABELS, comparison_table, evaluate_file
from train_tfidf_lr import PROB_COLUMNS, load_csv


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


def logits_to_probs(logits, mapping):
    """Softmax over the model's outputs, then reorder columns to OUR label order."""
    logits = torch.as_tensor(np.asarray(logits), dtype=torch.float32)
    p = torch.softmax(logits, dim=-1).numpy()
    our_order = [mapping.index(label) for label in LABELS]   # e.g. SUPPORT -> entailment column
    return p[:, our_order]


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


def load_splits(config):
    return {
        "train": load_csv(config["data"]["train_file"]),
        "val": load_csv(config["data"]["val_file"]),
        "dev": load_csv(config["data"]["dev_file"]),
    }


# ---------------------------------------------------------------- zero-shot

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
    """Return an (n, 3) array of probabilities in OUR label order (SUPPORT, NEI, CONTRADICT)."""
    model.eval()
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
        probs.append(logits_to_probs(model(**batch).logits.cpu(), mapping))
    return np.vstack(probs)


def run_zero_shot(config, args):
    name = config["model_name"]
    pred_dir = os.path.join(args.results_dir, "predictions")
    metrics_dir = os.path.join(args.results_dir, "metrics")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    device = pick_device(config["inference"]["device"])

    tokenizer = AutoTokenizer.from_pretrained(config["hf_model"])
    model = AutoModelForSequenceClassification.from_pretrained(config["hf_model"]).to(device)
    print(f"loaded {config['hf_model']} on {device}")
    mapping = build_label_mapping(model, config["label_map"])
    splits = load_splits(config)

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
    sanity_out = to_prediction_frame(sanity, p)
    sanity_out.insert(1, "claim", sanity["claim"].values)
    sanity_path = os.path.join(metrics_dir, f"{name}_sanity.csv")
    sanity_out.to_csv(sanity_path, index=False)
    print(f"\nsaved {sanity_path}")

    # 2. Truncation report.
    print(f"\n=== truncation at {config['tokenizer']['max_length']} tokens ===")
    trunc_path = os.path.join(metrics_dir, "deberta_truncation.csv")
    truncation_report(tokenizer, splits, config["tokenizer"]["max_length"]).to_csv(
        trunc_path, index=False)
    print(f"saved {trunc_path}")

    # 3. Predict val and dev (dev predictions are saved, not scored).
    print("\n=== inference ===")
    for split_name in ["val", "dev"]:
        df = splits[split_name]
        t0 = time.time()
        probs = predict_proba(model, tokenizer, df["evidence"].values, df["claim"].values,
                              mapping, config, device)
        secs = time.time() - t0
        out_path = os.path.join(pred_dir, f"{name}_{split_name}.csv")
        to_prediction_frame(df, probs).to_csv(out_path, index=False)
        print(f"{split_name}: {len(df)} pairs in {secs:.1f} s "
              f"({1000 * secs / len(df):.0f} ms/pair) -> saved {out_path}")

    # 4. Config copy next to the results, then evaluate val only.
    config_copy = os.path.join(metrics_dir, f"{name}_config.yaml")
    shutil.copy(args.config, config_copy)
    print(f"saved {config_copy}")
    evaluate_file(os.path.join(pred_dir, f"{name}_val.csv"), args.results_dir)


# ---------------------------------------------------------------- fine-tuning

def premises(df, input_type):
    """The first text of each pair: the evidence, or "" for the claim-only variant."""
    if input_type == "pair":
        return list(df["evidence"])
    if input_type == "claim_only":
        return [""] * len(df)
    raise ValueError(f"unknown input type '{input_type}' (use pair or claim_only)")


def encode(tokenizer, df, config, label_ids=None):
    """
    Tokenize (premise, claim) pairs, no padding yet (the collator pads each batch).
    Returns a list of dicts, one per pair. If label_ids (our label -> model id) is given,
    each dict also gets "labels"; without it the Trainer cannot compute any score,
    which is how we make sure dev is never scored.
    """
    enc = tokenizer(premises(df, config["input"]), list(df["claim"]),
                    truncation=config["tokenizer"]["truncation"],
                    max_length=config["tokenizer"]["max_length"])
    items = []
    for i in range(len(df)):
        item = {key: enc[key][i] for key in enc.keys()}
        if label_ids is not None:
            item["labels"] = label_ids[df["label"].iloc[i]]
        items.append(item)
    return items


def make_compute_metrics(mapping):
    """Val macro-F1 in our label space, computed by the Trainer after every epoch."""
    def compute_metrics(eval_pred):
        pred = [mapping[i] for i in np.argmax(eval_pred.predictions, axis=-1)]
        gold = [mapping[i] for i in eval_pred.label_ids]
        return {"macro_f1": f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)}
    return compute_metrics


def epoch_log(log_history, best_checkpoint):
    """
    Turn trainer.state.log_history into one row per epoch:
    epoch, step, train_loss, val_loss, val_macro_f1, selected (= best epoch).
    """
    rows = {}
    for entry in log_history:
        if "loss" not in entry and "eval_loss" not in entry:
            continue   # e.g. the final summary entry
        row = rows.setdefault(entry["step"], {"epoch": round(entry["epoch"], 2),
                                              "step": entry["step"]})
        if "loss" in entry:
            row["train_loss"] = entry["loss"]
        if "eval_loss" in entry:
            row["val_loss"] = entry["eval_loss"]
            row["val_macro_f1"] = entry["eval_macro_f1"]
    log = pd.DataFrame(list(rows.values()))
    best_step = int(best_checkpoint.rstrip("/").split("-")[-1]) if best_checkpoint else -1
    log["selected"] = log["step"] == best_step
    return log


def load_model_for_training(hf_model, **config_overrides):
    """
    Load the NLI model for fine-tuning (pretrained 3-way head kept, no new layer).
    config_overrides are passed to the model config, e.g. hidden_dropout_prob=0.0.
    """
    # dtype=float32 is required: this checkpoint is stored in float16 and transformers v5
    # loads the stored dtype by default. AdamW on float16 weights turns every weight into
    # NaN after the first step (its eps=1e-8 rounds to 0 in float16).
    model = AutoModelForSequenceClassification.from_pretrained(
        hf_model, dtype=torch.float32, **config_overrides)
    assert model.dtype == torch.float32, model.dtype

    # Gradient-accumulation fix (transformers 5.24 + DeBERTa). DeBERTa's forward() accepts
    # **kwargs, so the Trainer assumes the model itself averages the loss over the whole
    # accumulation window (via num_items_in_batch) and does NOT divide by
    # gradient_accumulation_steps. DeBERTa ignores that argument and returns the mean over
    # its own micro-batch only, so the loss (and the gradient) were SUMMED over the 4
    # micro-batches: 4x too large. With this flag False the Trainer divides by
    # gradient_accumulation_steps itself, so the loss is the mean over the 16 pairs.
    model.accepts_loss_kwargs = False
    return model


def check_ga_loss_scaling(config, tokenizer, df, label_ids, tmp_dir, tol=1e-4):
    """
    Smoke-test check: on one fixed batch of 8 pairs with dropout off, the logged training
    loss of one optimizer step must be the same with gradient_accumulation_steps=4
    (4 x 2 pairs) as with 1 (1 x 8 pairs). Runs on CPU; stops with an error if not.
    """
    short = {**config, "tokenizer": {**config["tokenizer"], "max_length": 128}}   # faster
    items = encode(tokenizer, df.head(8), short, label_ids)
    losses = {}
    for ga in [1, 4]:
        model = load_model_for_training(config["hf_model"], hidden_dropout_prob=0.0,
                                        attention_probs_dropout_prob=0.0, pooler_dropout=0.0)
        check_args = TrainingArguments(
            output_dir=os.path.join(tmp_dir, f"ga_check_{ga}"),
            per_device_train_batch_size=8 // ga, gradient_accumulation_steps=ga,
            max_steps=1, logging_steps=1, save_strategy="no", report_to="none",
            use_cpu=True, disable_tqdm=True,
        )
        trainer = Trainer(model=model, args=check_args, train_dataset=items,
                          data_collator=DataCollatorWithPadding(tokenizer))
        trainer.train()   # the logged loss is computed before the weight update
        losses[ga] = [h["loss"] for h in trainer.state.log_history if "loss" in h][0]
    diff = abs(losses[4] - losses[1])
    print(f"GA check (8 pairs, dropout off): loss with GA=1 {losses[1]:.6f}, "
          f"with GA=4 {losses[4]:.6f}, |diff| {diff:.2e} (ratio {losses[4] / losses[1]:.2f})")
    if diff > tol:
        raise SystemExit(
            f"GA CHECK FAILED: the training loss with gradient_accumulation_steps=4 "
            f"({losses[4]:.4f}) differs from the loss with 1 ({losses[1]:.4f}) by more than "
            f"{tol}. The Trainer is not averaging the loss over accumulation steps; "
            "see load_model_for_training().")
    print("GA check passed")


def run_fine_tune(config, args):
    if args.seed is None:
        raise SystemExit("--seed is required for --mode fine_tune")
    name = f"{config['model_name']}_seed{args.seed}"
    t_cfg = config["training"]
    splits = load_splits(config)

    if args.smoke_test:
        # Tiny run that only checks the code works; nothing goes to results/ or models/.
        tmp = tempfile.mkdtemp(prefix="smoke_")
        args.output_dir = os.path.join(tmp, "models")
        args.results_dir = os.path.join(tmp, "results")
        splits = {"train": splits["train"].sample(40, random_state=0),
                  "val": splits["val"].sample(20, random_state=0),
                  "dev": splits["dev"].sample(20, random_state=0)}
        print(f"SMOKE TEST: 40 train / 20 val / 20 dev pairs, 2 steps, writing to {tmp}")

    pred_dir = os.path.join(args.results_dir, "predictions")
    metrics_dir = os.path.join(args.results_dir, "metrics")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    run_dir = os.path.join(args.output_dir, name)   # checkpoints of this run
    if os.path.isdir(run_dir) and os.listdir(run_dir):
        raise SystemExit(f"{run_dir} already has files from an earlier run; "
                         "delete it or use another --output_dir")

    # Same seed -> same shuffling order and dropout masks.
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(config["hf_model"])
    model = load_model_for_training(config["hf_model"])   # float32 + GA fix, see there
    mapping = build_label_mapping(model, config["label_map"])
    label_ids = {label: mapping.index(label) for label in LABELS}   # our label -> model id
    print(f"our label -> model id: {label_ids}   input: {config['input']}")

    if args.smoke_test:
        check_ga_loss_scaling(config, tokenizer, splits["train"], label_ids, tmp)
        set_seed(args.seed)   # the check used random numbers; reset before the real run

    train_items = encode(tokenizer, splits["train"], config, label_ids)
    val_items = encode(tokenizer, splits["val"], config, label_ids)

    training_args = TrainingArguments(
        output_dir=run_dir,
        seed=args.seed,
        learning_rate=float(t_cfg["learning_rate"]),
        num_train_epochs=t_cfg["num_train_epochs"],
        per_device_train_batch_size=2 if args.smoke_test else t_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=1 if args.smoke_test else t_cfg["gradient_accumulation_steps"],
        per_device_eval_batch_size=2 if args.smoke_test else t_cfg["per_device_eval_batch_size"],
        max_steps=2 if args.smoke_test else -1,   # -1 = use num_train_epochs
        # transformers v5 removed warmup_ratio; a float < 1 here is read as a ratio.
        warmup_steps=float(t_cfg["warmup_ratio"]),
        weight_decay=t_cfg["weight_decay"],
        fp16=t_cfg["fp16"],
        # Evaluate, save and log once per epoch; reload the best epoch at the end.
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=t_cfg["metric_for_best_model"],
        greater_is_better=True,
        save_total_limit=t_cfg["save_total_limit"],
        save_only_model=True,   # weights only (no optimizer state): ~3x smaller on Drive
        report_to="none",
    )
    print(f"device: {training_args.device}   effective batch size: "
          f"{training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_items,
        eval_dataset=val_items,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),   # pads each batch to its longest pair
        compute_metrics=make_compute_metrics(mapping),
    )

    t0 = time.time()
    trainer.train()
    train_secs = time.time() - t0
    best_ckpt = trainer.state.best_model_checkpoint
    print(f"\ntraining took {train_secs / 60:.1f} min; best checkpoint: {best_ckpt} "
          f"(val macro-F1 {trainer.state.best_metric:.4f})")

    # The Trainer keeps the best AND the last checkpoint (~0.7 GB each). We only need the
    # best one later (challenge set, demo), so delete the others of THIS run.
    for ckpt in glob.glob(os.path.join(run_dir, "checkpoint-*")):
        if os.path.abspath(ckpt) != os.path.abspath(best_ckpt):
            shutil.rmtree(ckpt)
            print(f"deleted non-best checkpoint {ckpt}")

    # Per-epoch training log.
    log = epoch_log(trainer.state.log_history, best_ckpt)
    log_path = os.path.join(metrics_dir, f"{name}_train_log.csv")
    log.to_csv(log_path, index=False)
    print("\nper-epoch log:")
    print(log.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"saved {log_path}")

    # Predictions with the best model. Inputs have no labels, so nothing is scored here.
    for split_name in ["val", "dev"]:
        df = splits[split_name]
        logits = trainer.predict(encode(tokenizer, df, config)).predictions
        out_path = os.path.join(pred_dir, f"{name}_{split_name}.csv")
        to_prediction_frame(df, logits_to_probs(logits, mapping)).to_csv(out_path, index=False)
        print(f"saved {out_path} ({len(df)} rows)")

    # Config copy + run info.
    config_copy = os.path.join(metrics_dir, f"{name}_config.yaml")
    shutil.copy(args.config, config_copy)
    best_row = log[log["selected"]]
    run_info = {
        "model_name": name, "seed": args.seed, "smoke_test": args.smoke_test,
        "best_epoch": float(best_row["epoch"].iloc[0]) if len(best_row) else None,
        "best_val_macro_f1": trainer.state.best_metric,
        "best_checkpoint": best_ckpt,
        "train_minutes": round(train_secs / 60, 2),
        "device": str(training_args.device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    info_path = os.path.join(metrics_dir, f"{name}_run_info.json")
    with open(info_path, "w") as f:
        json.dump(run_info, f, indent=2)
    print(f"saved {config_copy}\nsaved {info_path}")

    # Evaluate val only (should match the best val macro-F1 above).
    evaluate_file(os.path.join(pred_dir, f"{name}_val.csv"), args.results_dir)


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=["zero_shot", "fine_tune"])
    parser.add_argument("--config", default="configs/deberta_zeroshot.yaml")
    parser.add_argument("--seed", type=int, default=None, help="fine_tune: training seed")
    parser.add_argument("--output_dir", default="models",
                        help="fine_tune: where checkpoints go (on Colab: a Google Drive path)")
    parser.add_argument("--results_dir", default="results",
                        help="where predictions/, metrics/ and figures/ are written")
    parser.add_argument("--smoke_test", action="store_true",
                        help="fine_tune: 40 train / 20 val pairs, 2 steps, temporary folder")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    assert config["labels"] == LABELS, f"label order {config['labels']} != {LABELS}"

    if args.mode == "zero_shot":
        run_zero_shot(config, args)
    else:
        run_fine_tune(config, args)

    # Val comparison table for every model that has a *_val.json in this results folder.
    metrics_dir = os.path.join(args.results_dir, "metrics")
    names = sorted(os.path.basename(p)[:-len("_val.json")]
                   for p in glob.glob(os.path.join(metrics_dir, "*_val.json")))
    table = comparison_table(names, metrics_dir).sort_values("macro_f1", ascending=False)
    print(f"\n=== val comparison (from {metrics_dir}/*_val.json) ===")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
