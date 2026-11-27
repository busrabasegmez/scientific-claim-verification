# Project notes

Running notes on findings. Every number comes from a file in `results/` (source given per table).
All scores are on the internal validation split (185 pairs); dev has not been scored.

## Finding 1: TF-IDF relies on claim wording

**Full model vs. claim-only ablation** (val; `results/metrics/tfidf_lr_val.json`,
`results/metrics/tfidf_claim_only_val.json`, chosen C from `*_c_search.csv`)

| model | features | C | macro-F1 | F1 SUPPORT | F1 NEI | F1 CONTRADICT |
|---|---|---|---|---|---|---|
| TF-IDF + LR | [c, e, \|c−e\|, c·e] | 1 | 0.465 | 0.468 | 0.457 | 0.472 |
| TF-IDF claim-only | c only | 100 | 0.424 | 0.512 | 0.409 | 0.351 |

**Train claims with at least one negation cue** (`results/metrics/tfidf_claim_only_negation_cues.csv`;
cues: not, no, never, none, cannot, without, lack, lacks, fail, fails, unable, unrelated, ineffective)

| label | claims | with cue | % |
|---|---|---|---|
| SUPPORT | 267 | 10 | 3.7 |
| NEI | 260 | 18 | 6.9 |
| CONTRADICT | 136 | 18 | 13.2 |

**Feature blocks among each class's top-20 positive weights** (`results/metrics/tfidf_lr_top_features.csv`)

| class | claim: | evid: | diff: | both: |
|---|---|---|---|---|
| SUPPORT | 14 | 0 | 6 | 0 |
| NEI | 6 | 1 | 13 | 0 |
| CONTRADICT | 10 | 0 | 10 | 0 |

**Example top CONTRADICT features** (same file): `claim:decreases` (0.675), `claim:has no` (0.551),
`claim:not` (0.492), `claim:encourages` (0.492), `claim:worsens` (0.483), `claim:slows the` (0.468).
Each also appears as a `diff:` feature with almost the same weight, because a claim word that is
absent from the abstract gives |c−e| = c.

**Interpretation.** The CONTRADICT signal looks like an annotation artifact: SciFact's refuted
claims were written by annotators who altered claims, and the model picks up the words they used
rather than checking the abstract. Those words are mostly *direction* changes (decreases, worsens,
encourages, slows) more than classic negation; only 13.2% of CONTRADICT train claims contain a
negation cue, so "not"/"no" alone cannot explain the model. Reading the evidence adds only
0.041 macro-F1 (0.465 vs 0.424), no `both:` feature (claim–evidence overlap) reaches any top-20
list, and only one `evid:` feature does, so TF-IDF + LR is mostly a claim-wording classifier.
For the challenge set this means negation and direction edits must be checked in both directions
(cue or direction words added to claims that are actually supported, and removed from claims that
are actually refuted), and paraphrases should replace these trigger words, so that a model scoring
well by claim wording alone is exposed. Caveat: one val split of 185 pairs, so differences of a
few points are within noise.

## Finding 2: Frozen embeddings help NEI, hurt CONTRADICT, and barely use the evidence

Frozen sentence embeddings (normalized), same pair recipe [u, v, |u−v|, u·v] and same logistic
regression / C grid as TF-IDF. mpnet = `sentence-transformers/all-mpnet-base-v2`,
pubmedbert = `pritamdeka/S-PubMedBert-MS-MARCO`.

**Val comparison** (`results/metrics/<model>_val.json`; chosen C from `<model>_c_search.csv`)

| model | C | macro-F1 | F1 SUPPORT | F1 NEI | F1 CONTRADICT |
|---|---|---|---|---|---|
| majority | – | 0.190 | 0.571 | 0.000 | 0.000 |
| tfidf_lr | 1 | 0.465 | 0.468 | 0.457 | 0.472 |
| tfidf_claim_only | 100 | 0.424 | 0.512 | 0.409 | 0.351 |
| sbert_mpnet | 1 | 0.508 | 0.553 | 0.633 | 0.338 |
| sbert_mpnet_claim_only | 0.1 | 0.417 | 0.407 | 0.409 | 0.436 |
| sbert_pubmedbert | 1 | 0.509 | 0.446 | 0.620 | 0.462 |
| sbert_pubmedbert_claim_only | 1 | 0.521 | 0.471 | 0.552 | 0.540 |

**Evidence gain = full minus claim-only macro-F1** (same files)

| representation | full | claim-only | gain |
|---|---|---|---|
| TF-IDF | 0.465 | 0.424 | +0.041 |
| mpnet | 0.508 | 0.417 | +0.091 |
| PubMedBERT | 0.509 | 0.521 | −0.012 |

**Unique abstracts longer than the model's max_seq_length (truncated)**
(`results/metrics/sbert_truncation.csv`)

| model | max_seq_length | train | val | dev |
|---|---|---|---|---|
| mpnet | 384 | 35.1% | 32.5% | 33.7% |
| pubmedbert | 350 | 30.6% | 28.9% | 28.3% |

**Interpretation.** Both embedding models gain mainly on NEI (F1 0.633 / 0.620 vs 0.457 for
TF-IDF), which fits embeddings capturing topical closeness between claim and abstract: an
off-topic or loosely related abstract is easier to spot. CONTRADICT gets worse with mpnet
(0.338 vs 0.472 for TF-IDF): a refuting abstract is usually on the same topic as the claim, so
the vectors look as similar as for SUPPORT, and the direction words that TF-IDF latched onto are
diluted when the claim is pooled into one vector. PubMedBERT claim-only matches or beats the full
model (0.521 vs 0.509), consistent with the claim-wording artifact from Finding 1 and with
overfitting risk: 3,072 dense features for 729 training pairs, against 768 for claim-only. All
of these are bi-encoders, which embed claim and abstract separately and only compare the two
pooled vectors, so they cannot check which sentence says what; a cross-encoder (the DeBERTa NLI
models next) reads claim and abstract together with attention between them and should use the
evidence better, though about a third of abstracts are also truncated here. Val has only 185
pairs, so gaps of about 0.01–0.04 (e.g. mpnet vs PubMedBERT, PubMedBERT full vs claim-only) are
not reliable yet; they need the grouped bootstrap CIs planned for the robustness stage.
