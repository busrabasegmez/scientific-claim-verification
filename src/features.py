"""
Feature builders for the classical models.

TF-IDF pair features: for a claim vector c and an evidence vector e,
    features = [c, e, |c - e|, c * e]
c and e come from ONE TfidfVectorizer fitted on train texts only.
"""

import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer


def pair_features(vectorizer, df):
    """Transform claims and evidence of df separately and stack [c, e, |c-e|, c*e]."""
    c = vectorizer.transform(df["claim"])
    e = vectorizer.transform(df["evidence"])
    return sp.hstack([c, e, abs(c - e), c.multiply(e)], format="csr")


def build_tfidf_pair_features(tfidf_cfg, train_df, other_dfs):
    """
    Fit a TfidfVectorizer on train texts (train claims + unique train abstracts) only,
    then build pair features for train and for every DataFrame in other_dfs.

    tfidf_cfg: the "tfidf" section of the config (dict).
    Returns: (vectorizer, X_train, [X_other, ...])
    """
    vectorizer = TfidfVectorizer(
        ngram_range=tuple(tfidf_cfg["ngram_range"]),
        lowercase=tfidf_cfg["lowercase"],
        stop_words=tfidf_cfg["stop_words"],
        min_df=tfidf_cfg["min_df"],
        sublinear_tf=tfidf_cfg["sublinear_tf"],
    )
    # Fit on train only: train claims + each train abstract ONCE.
    # An abstract cited by several claims appears in several pairs; counting it once
    # keeps min_df honest (a phrase from a single abstract cannot reach min_df=2).
    unique_abstracts = train_df.drop_duplicates("doc_id")["evidence"]
    train_texts = list(train_df["claim"]) + list(unique_abstracts)
    vectorizer.fit(train_texts)
    print(f"vectorizer fitted on {len(train_df)} train claim texts (one per pair) + "
          f"{len(unique_abstracts)} unique train abstracts")

    X_train = pair_features(vectorizer, train_df)
    X_others = [pair_features(vectorizer, df) for df in other_dfs]

    print(f"vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"total features : {X_train.shape[1]} (= 4 x vocabulary)")
    return vectorizer, X_train, X_others
