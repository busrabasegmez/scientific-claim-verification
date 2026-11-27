"""
Build claim-evidence pairs from the raw SciFact JSONL files.

Input  : data/raw/corpus.jsonl, data/raw/claims_train.jsonl, data/raw/claims_dev.jsonl
Output : data/processed/pairs_train_full.csv  (all official train pairs, with group_id)
         data/processed/pairs_train.csv       (train part of train_full)
         data/processed/pairs_val.csv         (internal validation part of train_full)
         data/processed/pairs_dev.csv         (official dev = FINAL TEST SET)

One row = one (claim, document) pair with a label: SUPPORT, CONTRADICT or NEI.
After the split, pairs marked "drop" in data/audit/nei_audit.csv are removed from
train, val and dev (pairs_train_full.csv is not filtered).
Claims that share a cited document are put in the same group (group_id), and the
train/validation split keeps whole groups together, so no document is in both.

Run from the project root:
    python src/data.py
"""

import json
import os

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
AUDIT_PATH = "data/audit/nei_audit.csv"

SPLIT_SEED = 42      # random_state for StratifiedGroupKFold
N_SPLITS = 5         # 5 folds -> fold 0 (~20%) becomes validation
VAL_FOLD = 0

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


# ---------------------------------------------------------------------------
# Grouping: connected components of the claim <-> document graph
# ---------------------------------------------------------------------------

def find(parent, x):
    """Union-find: return the root of x's set (with path compression)."""
    root = x
    while parent[root] != root:
        root = parent[root]
    # Path compression: point every node on the way directly to the root.
    while parent[x] != root:
        parent[x], x = root, parent[x]
    return root


def union(parent, a, b):
    """Union-find: merge the sets containing a and b."""
    root_a, root_b = find(parent, a), find(parent, b)
    if root_a != root_b:
        parent[root_b] = root_a


def add_group_ids(df, prefix):
    """
    Add a group_id column. Claims that share any document (directly or through a
    chain of other claims) get the same group_id. Every pair of a claim has its
    claim's group_id. Ids look like "<prefix>_g0000" and are numbered in order of
    the smallest claim_id in each group, so they are deterministic.
    """
    # Nodes are tagged tuples so claim 5 and doc 5 are different nodes.
    parent = {}
    for claim_id, doc_id in zip(df["claim_id"], df["doc_id"]):
        c, d = ("claim", claim_id), ("doc", doc_id)
        parent.setdefault(c, c)
        parent.setdefault(d, d)
        union(parent, c, d)   # each pair is an edge claim <-> doc

    # Map each root to a readable, deterministic group number.
    claim_ids = sorted(df["claim_id"].unique())
    root_to_gid = {}
    claim_to_gid = {}
    for claim_id in claim_ids:
        root = find(parent, ("claim", claim_id))
        if root not in root_to_gid:
            root_to_gid[root] = f"{prefix}_g{len(root_to_gid):04d}"
        claim_to_gid[claim_id] = root_to_gid[root]

    df = df.copy()
    df["group_id"] = df["claim_id"].map(claim_to_gid)
    return df


def print_group_summary(name, df):
    """Print number of groups, the 5 largest groups (in claims) and singleton groups."""
    claims_per_group = df.groupby("group_id")["claim_id"].nunique().sort_values(ascending=False)
    print(f"\n=== groups: {name} ===")
    print(f"groups: {len(claims_per_group)}")
    print(f"5 largest groups (claims): {claims_per_group.head(5).tolist()}")
    print(f"groups with 1 claim: {(claims_per_group == 1).sum()}")


# ---------------------------------------------------------------------------
# Train / validation split
# ---------------------------------------------------------------------------

def split_train_val(df):
    """
    Split train_full into train and val with StratifiedGroupKFold.
    y = label (keeps label mix similar), groups = group_id (no group in both).
    Fold VAL_FOLD is the validation set.
    """
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SPLIT_SEED)
    folds = list(sgkf.split(df, y=df["label"], groups=df["group_id"]))
    train_idx, val_idx = folds[VAL_FOLD]

    train = df.iloc[train_idx].copy()
    val = df.iloc[val_idx].copy()
    train["split"] = "train"
    val["split"] = "val"
    return train, val


def print_split_summary(name, df):
    """Print claims, pairs and label percentages for one split."""
    pct = (df["label"].value_counts(normalize=True) * 100).round(1)
    print(f"{name:6s} claims: {df['claim_id'].nunique():4d}  pairs: {len(df):4d}  "
          f"labels %: " + ", ".join(f"{k} {v}" for k, v in pct.items()))


def check_no_leakage(train, val, dev):
    """Assert train and val share no group or document; report train_full/dev doc overlap."""
    shared_groups = set(train["group_id"]) & set(val["group_id"])
    shared_docs = set(train["doc_id"]) & set(val["doc_id"])
    assert not shared_groups, f"group_ids in both train and val: {sorted(shared_groups)[:10]}"
    assert not shared_docs, f"doc_ids in both train and val: {sorted(shared_docs)[:10]}"
    print("\nOK: no group_id and no doc_id appear in both train and val")

    # Official SciFact train and dev can cite the same documents. We cannot change
    # the official split, so we only report this.
    train_full_docs = set(train["doc_id"]) | set(val["doc_id"])
    overlap = train_full_docs & set(dev["doc_id"])
    print(f"NOTE: {len(overlap)} doc_ids appear in both train_full and dev "
          f"(out of {dev['doc_id'].nunique()} dev doc_ids); reported only, not removed")


# ---------------------------------------------------------------------------
# NEI audit: drop cited_unannotated pairs that the manual audit rejected
# ---------------------------------------------------------------------------

def apply_nei_audit(splits, audit_path):
    """
    Remove pairs marked decision == "drop" in the NEI audit sheet.
    splits: dict name -> DataFrame (train, val, dev). Returns a new dict.
    Runs AFTER the train/val split, so the split itself does not change.
    """
    # keep_default_na=False: read empty cells as "" instead of NaN.
    audit = pd.read_csv(audit_path, keep_default_na=False)

    # Every audited pair must exist in the data (train, val or dev).
    all_ids = set().union(*(set(df["pair_id"]) for df in splits.values()))
    missing = set(audit["pair_id"]) - all_ids
    assert not missing, f"audit pair_ids not found in the data: {sorted(missing)}"

    drop_ids = set(audit.loc[audit["decision"] == "drop", "pair_id"])
    print(f"\n=== NEI audit ({audit_path}) ===")
    print(f"audited pairs: {len(audit)}, marked drop: {len(drop_ids)}")

    cleaned = {}
    for name, df in splits.items():
        keep = ~df["pair_id"].isin(drop_ids)
        print(f"{name:6s} removed: {(~keep).sum()}  pairs: {len(df)} -> {keep.sum()}")
        cleaned[name] = df[keep].copy()
    return cleaned


def main():
    corpus = load_corpus(os.path.join(RAW_DIR, "corpus.jsonl"))
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1) Build pairs (unchanged logic).
    train_full = build_pairs(read_jsonl(os.path.join(RAW_DIR, "claims_train.jsonl")), corpus)
    dev = build_pairs(read_jsonl(os.path.join(RAW_DIR, "claims_dev.jsonl")), corpus)
    print_summary("train_full", train_full)
    print_summary("dev", dev)

    # 2) Groups, computed separately for train_full and dev.
    train_full = add_group_ids(train_full, "train")
    dev = add_group_ids(dev, "dev")
    print_group_summary("train_full", train_full)
    print_group_summary("dev", dev)

    # 3) Grouped, stratified train / val split of train_full.
    train, val = split_train_val(train_full)
    dev["split"] = "dev"

    # 3b) Apply the NEI audit (after the split, so the split does not move).
    #     train_full is NOT filtered: pairs_train_full.csv stays as built.
    cleaned = apply_nei_audit({"train": train, "val": val, "dev": dev}, AUDIT_PATH)
    train, val, dev = cleaned["train"], cleaned["val"], cleaned["dev"]

    # Flag dev pairs whose document also appears in official train (train_full).
    # Useful later to compare dev scores on seen vs. unseen abstracts.
    dev["doc_in_train"] = dev["doc_id"].isin(set(train_full["doc_id"]))
    print("\ndev pairs with doc_in_train:")
    print(dev["doc_in_train"].value_counts().to_string())

    print("\n=== splits ===")
    for name, df in [("train", train), ("val", val), ("dev", dev)]:
        print_split_summary(name, df)

    # 4) Leakage checks.
    check_no_leakage(train, val, dev)

    # 5) Save. train_full keeps group_id but has no split column.
    outputs = [
        ("pairs_train_full.csv", train_full),
        ("pairs_train.csv", train),
        ("pairs_val.csv", val),
        ("pairs_dev.csv", dev),
    ]
    print()
    for out_file, df in outputs:
        out_path = os.path.join(OUT_DIR, out_file)
        df.to_csv(out_path, index=False)
        print(f"saved {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
