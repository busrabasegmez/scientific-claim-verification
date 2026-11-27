# Data card

## Source

- **Dataset:** SciFact (Wadden et al., 2020, *Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020).
- **Download:** https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
- **License:** CC BY-NC 2.0.

Task: given a scientific claim and one evidence abstract, predict SUPPORT, CONTRADICT or NEI
(not enough info). Labels judge support **within the given abstract only**, not scientific truth.

## Files

### `data/raw/` (untouched SciFact release files)

| File | Holds |
|---|---|
| `corpus.jsonl` | 5,183 abstracts: `doc_id`, `title`, `abstract` (list of sentences), `structured` |
| `claims_train.jsonl` | 809 official train claims: `id`, `claim`, `evidence`, `cited_doc_ids` |
| `claims_dev.jsonl` | 300 official dev claims (same fields). **Used as our final test set.** |
| `claims_test.jsonl` | 300 official test claims, no labels. Not used. |
| `cross_validation/` | Official CV folds from the release. Not used. |

In a claim, `evidence` maps `doc_id` -> list of `{"sentences": [...], "label": "SUPPORT"|"CONTRADICT"}`.
`cited_doc_ids` are the documents the claim was written from.

### `data/processed/` (written by `src/data.py`)

| File | Holds |
|---|---|
| `pairs_train_full.csv` | All 919 pairs from official train, with `group_id`. **Before** the NEI audit; no `split` column. |
| `pairs_train.csv` | Train part of train_full, after the NEI audit (729 pairs). |
| `pairs_val.csv` | Internal validation part of train_full, after the NEI audit (185 pairs). |
| `pairs_dev.csv` | Official dev pairs after the NEI audit (335 pairs). **Final test set.** |

### `data/audit/`

| File | Holds |
|---|---|
| `nei_audit.csv` | Final NEI audit decisions (read by `src/data.py`). |
| `nei_audit.md` | Audit sheet for reading: each audited claim with its numbered abstract sentences. |

### Columns

| Column | Meaning |
|---|---|
| `pair_id` | `<claim_id>_<doc_id>`, unique per pair |
| `claim_id` | SciFact claim id |
| `doc_id` | SciFact corpus document id |
| `claim` | Claim text (whitespace normalized only) |
| `evidence` | Title + full abstract, joined with single spaces |
| `sentences` | Abstract sentences as a JSON list string (title not included) |
| `rationale_idx` | JSON list of rationale sentence indices (union over annotators); `[]` for NEI |
| `label` | `SUPPORT`, `CONTRADICT` or `NEI` |
| `nei_source` | For NEI rows: `no_evidence_claim` or `cited_unannotated`; empty otherwise |
| `group_id` | Connected-component id (`train_gXXXX` or `dev_gXXXX`), see Grouping |
| `split` | `train`, `val` or `dev` (not in `pairs_train_full.csv`) |
| `doc_in_train` | Dev only: `True` if the abstract also appears in train_full |

Preprocessing: whitespace is normalized and nothing else. No lowercasing, no stop-word removal
(keeps "not", "no"), no stemming. Numbers, units and qualifiers are kept.

## Pair construction

One row = one (claim, document) pair.

- **SUPPORT / CONTRADICT:** every document in a claim's `evidence` field, with its annotated label.
- **NEI, `no_evidence_claim`:** the claim has an empty `evidence` field. Each of its `cited_doc_ids`
  becomes an NEI pair.
- **NEI, `cited_unannotated`:** the claim has evidence for some documents, but cites others that have
  no annotation. Those cited documents become NEI pairs. A missing annotation is not proof that the
  abstract has no evidence, which is why these pairs were audited (next section).

Duplicate entries in `cited_doc_ids` are removed (this happens once, for claim 1245).

## NEI audit

All 42 `cited_unannotated` pairs (17 train, 8 val, 17 dev) were checked by reading the abstract
against the claim. Decisions were drafted by an AI assistant with sentence-level reasons and a
confidence level (high / medium / low), then reviewed and accepted by the author.

- A pair was **dropped** when the abstract appears to contain supporting or refuting sentences
  (the NEI label is probably wrong), or when the case was low confidence.
- **Result:** 33 kept, 9 dropped (5 train, 0 val, 4 dev).
  Of the 9 drops, 7 were judged to contain evidence and 2 were dropped as low confidence.
- Dropped pairs are removed, not relabeled.
- The audit is applied **after** the train/val split, so the split assignment of every other pair
  does not change. `pairs_train_full.csv` is left unfiltered.

Decisions, confidence and notes: [`data/audit/nei_audit.csv`](audit/nei_audit.csv)
(columns `audit_no, pair_id, split, claim, decision, draft_confidence, note`).

## Grouping and split

- **Groups:** build a graph with claims and documents as nodes and one edge per pair. Each connected
  component is one group, so claims that share a cited document (directly or through a chain) end up
  in the same group. Computed separately for train_full (490 groups) and dev (247 groups).
- **Train / val:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on train_full,
  with `y = label` and `groups = group_id`. Fold 0 is validation. No group and no document is in both
  train and val (asserted in the script).
- **Official dev = final test set.** No training, tuning or threshold choice on it.

## Final counts (after the NEI audit)

From the `python src/data.py` output:

| Split | Claims | Pairs | SUPPORT | NEI | CONTRADICT |
|---|---|---|---|---|---|
| train | 651 | 729 | 296 (40.6%) | 278 (38.1%) | 155 (21.3%) |
| val | 158 | 185 | 74 (40.0%) | 72 (38.9%) | 39 (21.1%) |
| dev | 300 | 335 | 138 (41.2%) | 126 (37.6%) | 71 (21.2%) |

NEI by source: train 266 `no_evidence_claim` + 12 `cited_unannotated`; val 64 + 8; dev 113 + 13.

## Train/dev document overlap

The official SciFact train and dev claims can cite the same abstracts. We do not change the official
split. We only report the overlap:

- **179 of 279** dev documents also appear in train_full.
- **214 of 335** dev pairs use such a document (`doc_in_train = True`); 121 do not.

The claims are different, but the model may have seen the abstract text during training. Use
`doc_in_train` to compare dev scores on seen and unseen abstracts.

## How to reproduce

From the project root:

```bash
mkdir -p data/raw
curl -L https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz | tar -xz -C data/raw --strip-components=1
python src/data.py
```
