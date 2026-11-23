"""
Build an audit sheet for the tentative NEI pairs (nei_source == "cited_unannotated").

These are documents a claim cites but that have no annotated evidence. A missing
annotation is not proof that the document lacks evidence, so we read them by hand.

Input  : data/processed/pairs_train.csv, pairs_val.csv, pairs_dev.csv (read only)
Output : data/audit/nei_audit.md   (easy-to-read sheet: claim + numbered abstract sentences)
         data/audit/nei_audit.csv  (audit_no, pair_id, split, claim, decision, note)

Run from the project root:
    python src/make_nei_audit.py
"""

import json
import os

import pandas as pd

IN_DIR = "data/processed"
OUT_DIR = "data/audit"
SPLIT_FILES = ["pairs_train.csv", "pairs_val.csv", "pairs_dev.csv"]


def get_title(evidence, sentences):
    """The evidence column is 'title + " " + sentences joined by spaces'. Strip the sentences off."""
    body = " ".join(sentences)
    assert evidence.endswith(body), "evidence text does not end with the abstract sentences"
    return evidence[: len(evidence) - len(body)].strip()


def main():
    # keep_default_na=False: empty nei_source stays "" instead of becoming NaN.
    df = pd.concat(
        [pd.read_csv(os.path.join(IN_DIR, f), keep_default_na=False) for f in SPLIT_FILES],
        ignore_index=True,
    )
    audit = df[df["nei_source"] == "cited_unannotated"].reset_index(drop=True)
    audit.insert(0, "audit_no", range(1, len(audit) + 1))

    print("cited_unannotated pairs per split:")
    print(audit["split"].value_counts().to_string())
    print(f"total: {len(audit)}")

    os.makedirs(OUT_DIR, exist_ok=True)

    # Markdown sheet for reading.
    lines = ["# NEI audit: cited but unannotated documents", ""]
    for _, row in audit.iterrows():
        sentences = json.loads(row["sentences"])
        lines += [
            f"## {row['audit_no']}. {row['pair_id']}",
            "",
            f"- split: {row['split']}",
            f"- claim: **{row['claim']}**",
            f"- title: {get_title(row['evidence'], sentences)}",
            "",
        ]
        # Numbered list starting at 0, so numbers match the sentence indices.
        lines += [f"{i}. {s}" for i, s in enumerate(sentences)]
        lines.append("")
    md_path = os.path.join(OUT_DIR, "nei_audit.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # CSV sheet for decisions (decision and note left empty for manual filling).
    sheet = audit[["audit_no", "pair_id", "split", "claim"]].copy()
    sheet["decision"] = ""
    sheet["note"] = ""
    csv_path = os.path.join(OUT_DIR, "nei_audit.csv")
    sheet.to_csv(csv_path, index=False)

    print(f"saved {md_path}")
    print(f"saved {csv_path}")


if __name__ == "__main__":
    main()
