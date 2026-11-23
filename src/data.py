"""
Build claim-evidence pairs from the raw SciFact JSONL files.

Input  : data/raw/corpus.jsonl, data/raw/claims_train.jsonl, data/raw/claims_dev.jsonl
Output : data/processed/pairs_train_full.csv, data/processed/pairs_dev.csv

One row = one (claim, document) pair with a label: SUPPORT, CONTRADICT or NEI.
No train/validation split happens here (that is the next step).

Run from the project root:
    python src/data.py
"""

import json
import os

import pandas as pd

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"

COLUMNS = [
    "pair_id", "claim_id", "doc_id", "claim", "evidence",
    "sentences", "rationale_idx", "label", "nei_source",
]


def normalize_whitespace(text):
    """Collapse runs of spaces/newlines/tabs into one space. Nothing else is changed."""
    return " ".join(text.split())


def read_jsonl(path):
    """Read a JSONL file (one JSON object per line) into a list of dicts."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(path):
    """Return a dict: doc_id (int) -> {"title": str, "sentences": [str, ...]}."""
    corpus = {}
    for doc in read_jsonl(path):
        corpus[int(doc["doc_id"])] = {
            "title": normalize_whitespace(doc["title"]),
            "sentences": [normalize_whitespace(s) for s in doc["abstract"]],
        }
    return corpus


def make_row(claim, doc_id, corpus, label, rationale_idx, nei_source):
    """Build one output row (a dict) for a single claim-document pair."""
    doc = corpus[doc_id]
    # Evidence text = title + all abstract sentences, separated by single spaces.
    evidence_text = doc["title"] + " " + " ".join(doc["sentences"])
    return {
        "pair_id": f"{claim['id']}_{doc_id}",
        "claim_id": claim["id"],
        "doc_id": doc_id,
        "claim": normalize_whitespace(claim["claim"]),
        "evidence": evidence_text,
        "sentences": json.dumps(doc["sentences"]),   # list stored as a JSON string
        "rationale_idx": json.dumps(rationale_idx),   # e.g. "[2, 5]" or "[]"
        "label": label,
        "nei_source": nei_source,                     # "" for SUPPORT / CONTRADICT
    }


def build_pairs(claims, corpus):
    """Turn a list of claims into a DataFrame of claim-document pairs."""
    rows = []
    for claim in claims:
        # Note: keys of "evidence" are strings in the JSON, cited_doc_ids are ints.
        evidence = {int(doc_id): entries for doc_id, entries in claim["evidence"].items()}
        cited_raw = [int(d) for d in claim["cited_doc_ids"]]
        # Remove duplicate cited ids (keeps order). Some raw claims list a doc twice.
        cited = list(dict.fromkeys(cited_raw))
        if len(cited) < len(cited_raw):
            print(f"NOTE: claim {claim['id']} lists a cited doc more than once; duplicates dropped")

        # (a) Documents with annotated evidence -> SUPPORT or CONTRADICT.
        for doc_id, entries in evidence.items():
            labels = {e["label"] for e in entries}
            if len(labels) > 1:
                print(f"WARNING: claim {claim['id']}, doc {doc_id} has mixed labels {labels}")
            label = entries[0]["label"]
            # Union of rationale sentence indices across all evidence entries.
            rationale = sorted({i for e in entries for i in e["sentences"]})
            rows.append(make_row(claim, doc_id, corpus, label, rationale, ""))

        # (b) Claim has no evidence at all -> every cited doc is NEI.
        if not evidence:
            for doc_id in cited:
                rows.append(make_row(claim, doc_id, corpus, "NEI", [], "no_evidence_claim"))

        # (c) Claim has evidence, but some cited docs were not annotated -> NEI (tentative).
        else:
            for doc_id in cited:
                if doc_id not in evidence:
                    rows.append(make_row(claim, doc_id, corpus, "NEI", [], "cited_unannotated"))

    return pd.DataFrame(rows, columns=COLUMNS)


def print_summary(name, df):
    """Print counts of claims, pairs, labels and NEI sources."""
    print(f"\n=== {name} ===")
    print(f"claims: {df['claim_id'].nunique()}")
    print(f"pairs : {len(df)}")
    print("pairs per label:")
    print(df["label"].value_counts().to_string())
    print("pairs per nei_source (NEI rows only):")
    print(df.loc[df["label"] == "NEI", "nei_source"].value_counts().to_string())


def main():
    corpus = load_corpus(os.path.join(RAW_DIR, "corpus.jsonl"))
    os.makedirs(OUT_DIR, exist_ok=True)

    splits = [
        ("claims_train.jsonl", "pairs_train_full.csv"),
        ("claims_dev.jsonl", "pairs_dev.csv"),
    ]
    for claims_file, out_file in splits:
        claims = read_jsonl(os.path.join(RAW_DIR, claims_file))
        df = build_pairs(claims, corpus)
        out_path = os.path.join(OUT_DIR, out_file)
        df.to_csv(out_path, index=False)
        print_summary(out_path, df)


if __name__ == "__main__":
    main()
