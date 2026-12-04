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

## Finding 3: A zero-shot NLI cross-encoder beats all trained baselines

`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, used as is (no SciFact training). Input is one
sequence (premise = evidence, hypothesis = claim), max 512 tokens, only the abstract is truncated.
NLI labels mapped by name: entailment → SUPPORT, neutral → NEI, contradiction → CONTRADICT;
pred = argmax of the softmax.

**Val comparison** (`results/metrics/<model>_val.json`)

| model | macro-F1 | F1 SUPPORT | F1 NEI | F1 CONTRADICT |
|---|---|---|---|---|
| **deberta_zeroshot** | **0.620** | 0.676 | 0.650 | 0.535 |
| sbert_pubmedbert_claim_only | 0.521 | 0.471 | 0.552 | 0.540 |
| sbert_pubmedbert | 0.509 | 0.446 | 0.620 | 0.462 |
| sbert_mpnet | 0.508 | 0.553 | 0.633 | 0.338 |
| tfidf_lr | 0.465 | 0.468 | 0.457 | 0.472 |
| tfidf_claim_only | 0.424 | 0.512 | 0.409 | 0.351 |
| sbert_mpnet_claim_only | 0.417 | 0.407 | 0.409 | 0.436 |
| majority | 0.190 | 0.571 | 0.000 | 0.000 |

**CONTRADICT on val** (`results/metrics/deberta_zeroshot_val.json`): recall 0.487 (19 of 39);
11 of the 39 CONTRADICT pairs are predicted NEI and 9 SUPPORT.

**Pairs longer than 512 tokens (end of abstract cut off)** (`results/metrics/deberta_truncation.csv`)

| split | pairs | truncated | % | median tokens |
|---|---|---|---|---|
| train | 729 | 109 | 15.0% | 287 |
| val | 185 | 34 | 18.4% | 281 |
| dev | 335 | 39 | 11.6% | 284 |

**Sanity check on the day-1 examples** (`results/metrics/deberta_zeroshot_sanity.csv`)

| pair | claim | gold | pred | p_sup | p_nei | p_ref |
|---|---|---|---|---|---|---|
| 9_44265107 | 32% of liver transplantation programs required patients to discontinue methadone treatment in 2001. | SUPPORT | NEI | 0.071 | 0.885 | 0.044 |
| 2_13734012 | 1 in 5 million in UK have abnormal PrP positivity. | CONTRADICT | NEI | 0.260 | 0.645 | 0.095 |
| 0_31715818 | 0-dimensional biomaterials lack inductive properties. | NEI | NEI | 0.045 | 0.887 | 0.068 |

Neither miss is caused by truncation (the two pairs are 355 and 399 tokens). The rationale for
claim 9 confirms "32% of all programs" but does not mention 2001; the rationale for claim 2
reports "493 per million population" (`data/processed/pairs_train.csv`).

**Interpretation.** Without seeing a single SciFact example, the zero-shot cross-encoder scores
at least about 0.10 macro-F1 above every trained model (0.620 vs 0.521 for the best, PubMedBERT
claim-only, and 0.509 for the best full-pair model). Because it was never trained on SciFact, it
cannot have learned the claim-wording artifacts from Findings 1–2, so its score has to come from
reading the claim against the evidence, which attention between the two texts makes possible. It
is conservative and leans to NEI: 11 of 39 contradictions become NEI, and two of the three day-1
examples fall to NEI on details a strict NLI reader will not bridge, the missing "2001" in the
methadone abstract and the numeric mismatch in the prion example (493 per million vs a claimed
1 in 5 million). This motivates numeric variants in the challenge set and fine-tuning on SciFact
to calibrate the NEI boundary. Caveat as before: 185 val pairs, no confidence intervals yet.

## Training note: gradient accumulation fix

**Problem.** The first fine-tuning runs (commit `f308cc2`, "results v1": deberta_ft 0.779 ± 0.005,
claim-only 0.415 ± 0.009 val macro-F1; `results/metrics/deberta_ft_seed_summary.csv`) logged an
epoch-1 train loss of about 2.7 against a val loss of about 0.64 (`results/metrics/deberta_ft_seed*_train_log.csv`).
Cause, in transformers 5.24: DeBERTa's `forward()` accepts `**kwargs`, so the Trainer assumes
the model averages the loss over the whole gradient-accumulation window itself (via
`num_items_in_batch`) and skips dividing by `gradient_accumulation_steps`. DeBERTa ignores that
argument and returns the mean over its own micro-batch of 4 pairs, so the loss **and the
gradient** were summed over the 4 micro-batches, i.e. 4x the mean over the 16 pairs.

**Check** (run locally, not saved to `results/`): one optimizer step on the same 16 training
pairs, dropout off. Batch 4 x GA 4 logged a loss of exactly 4.00x the true mean cross-entropy
and a gradient norm of 71.5; batch 16 x GA 1 logged 1.00x and 17.9. This fits the logs:
2.74 / 4 = 0.69, close to the epoch-1 val loss of 0.645 (seed 1).

**Impact on v1.** Val loss, val macro-F1, best-epoch selection and predictions are computed
correctly; only the `train_loss` column must be read divided by 4. Training itself was affected
mainly through gradient clipping (`max_grad_norm` 1.0): AdamW largely cancels a constant gradient
scale, and steps whose gradient norm is far above 1 are clipped to norm 1 either way, but steps
with a true norm between 0.25 and 1 were clipped in v1 and would not be in a correct run. The
effect on scores is expected to be small but is not measured until the runs are repeated.

**Fix** (`src/train_transformer.py`, `load_model_for_training`): `model.accepts_loss_kwargs =
False`, so the Trainer divides by `gradient_accumulation_steps` and the loss is the mean over
the effective batch. The smoke test now checks this on 8 fixed pairs with dropout off: the
loss with GA = 4 must equal the loss with GA = 1 within 1e-4 (after the fix: 0.110881 vs
0.110882; with the fix undone the check fails at ratio 4.00).
