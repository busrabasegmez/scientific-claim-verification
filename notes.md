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
