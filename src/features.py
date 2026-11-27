"""
Feature builders for the classical models.

TF-IDF pair features: for a claim vector c and an evidence vector e,
    features = [c, e, |c - e|, c * e]
c and e come from ONE TfidfVectorizer fitted on train texts only.
"""

import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

# Prefixes for the four feature blocks, in the order they are stacked.
BLOCK_PREFIXES = ["claim", "evid", "diff", "both"]


def fit_tfidf_vectorizer(tfidf_cfg, train_df):
    """
    Fit a TfidfVectorizer on train texts only: each train claim ONCE + each
    train abstract ONCE.

    A claim citing several documents, or an abstract cited by several claims,
    appears in several pairs; counting each text once keeps min_df and IDF honest
    (a phrase from a single text cannot reach min_df=2).

    tfidf_cfg: the "tfidf" section of the config (dict).
    """
    vectorizer = TfidfVectorizer(
        ngram_range=tuple(tfidf_cfg["ngram_range"]),
        lowercase=tfidf_cfg["lowercase"],
        stop_words=tfidf_cfg["stop_words"],
        min_df=tfidf_cfg["min_df"],
        sublinear_tf=tfidf_cfg["sublinear_tf"],
    )
    unique_claims = train_df.drop_duplicates("claim_id")["claim"]
    unique_abstracts = train_df.drop_duplicates("doc_id")["evidence"]
    vectorizer.fit(list(unique_claims) + list(unique_abstracts))
    print(f"vectorizer fitted on {len(unique_claims)} unique train claims + "
          f"{len(unique_abstracts)} unique train abstracts")
    print(f"vocabulary size: {len(vectorizer.vocabulary_)}")
    return vectorizer


def pair_features(vectorizer, df):
    """Transform claims and evidence of df separately and stack [c, e, |c-e|, c*e]."""
    c = vectorizer.transform(df["claim"])
    e = vectorizer.transform(df["evidence"])
    return sp.hstack([c, e, abs(c - e), c.multiply(e)], format="csr")


def claim_features(vectorizer, df):
    """Claim vector c only (used by the claim-only ablation)."""
    return vectorizer.transform(df["claim"]).tocsr()


def pair_feature_names(vectorizer):
    """Names for the pair features, e.g. "claim:not", "diff:not", in stacking order."""
    terms = vectorizer.get_feature_names_out()
    return [f"{prefix}:{term}" for prefix in BLOCK_PREFIXES for term in terms]


def build_tfidf_pair_features(tfidf_cfg, train_df, other_dfs):
    """
    Fit the vectorizer on train texts only, then build pair features for train
    and for every DataFrame in other_dfs.

    Returns: (vectorizer, X_train, [X_other, ...])
    """
    vectorizer = fit_tfidf_vectorizer(tfidf_cfg, train_df)
    X_train = pair_features(vectorizer, train_df)
    X_others = [pair_features(vectorizer, df) for df in other_dfs]
    print(f"total features : {X_train.shape[1]} (= 4 x vocabulary)")
    return vectorizer, X_train, X_others
