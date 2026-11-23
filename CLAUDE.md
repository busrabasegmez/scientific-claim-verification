# Project: Evidence-Based Scientific Claim Verification and Semantic Robustness

Course project (ECE 544). Student: Büşra Başeğmez Şahin.
The student is new to NLP and is learning by building this project.

## How to work with me
- Before writing code for a new concept, explain it in a few sentences with a tiny example.
- Work one step at a time. After each step, tell me what files changed and how to run them.
- Keep code simple and commented. Prefer plain functions over clever abstractions.
- Never invent results. Numbers in reports must come from files in `results/`.

## Task
Given a scientific claim and an evidence abstract, predict one of three labels:
SUPPORT, CONTRADICT (= Refutes), NEI (= not enough info).
The system judges support within the given text only, not universal scientific truth.

## Data
- Dataset: SciFact (raw files in `data/raw/`: corpus.jsonl, claims_train.jsonl, claims_dev.jsonl).
- Source: https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
- SUPPORT/CONTRADICT pairs come from each claim's `evidence` field.
- NEI pairs: claims with empty `evidence`, paired with their `cited_doc_ids`.
  A missing annotation is NOT proof that a document lacks evidence.
- Evidence text = title + full abstract. Keep sentence lists in a separate column.

## Non-negotiable rules (leakage prevention)
1. Official `claims_dev.jsonl` is the FINAL TEST SET. Never train, tune or pick thresholds on it.
2. Split official train into train / internal validation with GroupShuffleSplit.
   Groups = connected components of claims that share any cited document.
3. TF-IDF vectorizers, scalers and hyperparameters are fitted/chosen on train / validation only.
4. Challenge-set claims come from the dev set and never enter training.
5. Augmentation (if done) uses training claims only.

## Preprocessing rules
- Normalize whitespace only. Do NOT remove stop words (keeps "not", "no") and do NOT stem.
- Keep numbers, units and qualifiers.

## Shared output format
Every model writes `results/predictions/<model>_<split>.csv` with columns:
`pair_id, group_id, variant_type, gold, pred, p_sup, p_nei, p_ref`
`src/evaluate.py` computes all metrics from these files.

## Reproducibility
- Random seeds fixed and logged (transformer: seeds 1, 2, 3).
- Every experiment's settings live in `configs/*.yaml` and are saved next to its results.

## Folder layout
- `configs/`      experiment settings
- `data/raw/`     untouched SciFact files (not edited)
- `data/processed/` pairs_train.csv, pairs_val.csv, pairs_dev.csv
- `data/challenge/` challenge set + annotation sheets
- `src/`          data.py, features.py, train_classical.py, train_transformer.py, evaluate.py
- `notebooks/`    exploration and error analysis only (import from src/)
- `results/`      predictions/, metrics/, figures/
- `app/`          streamlit_app.py

## Scope (full proposal, implemented step by step)
Core: majority baseline, TF-IDF + LR, SBERT + LR (all-mpnet-base-v2 and the biomedical
S-PubMedBert-MS-MARCO), DeBERTa NLI zero-shot and fine-tuned (3 seeds).
Robustness: challenge set of ~100 dev claims x up to 2 variants (paraphrase, negation,
numeric, scope), second annotator on a subset with Cohen's kappa, robustness metrics,
grouped bootstrap CIs, error analysis.
Augmentation: same transformer trained on original / + reviewed paraphrases /
+ reviewed semantic edits, with equal training budgets, training claims only.
Delivery: Streamlit demo, then exploratory PDF mode (PyMuPDF, BM25 / embedding
retrieval, Recall@k) evaluated separately from SciFact.
Order: finish the core comparison first, then robustness, augmentation, demo, PDF mode.
