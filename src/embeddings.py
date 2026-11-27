"""
Frozen sentence embeddings (SentenceTransformer) with an on-disk cache.

For each split, unique claims (by claim_id) and unique evidence texts (by doc_id)
are encoded once and saved to
    <cache_dir>/<short_name>/<split>_claims.npy  (+ _claims.json with the texts)
    <cache_dir>/<short_name>/<split>_evidence.npy (+ _evidence.json)
On a rerun the cache is reused if the texts are exactly the same.

Pair features: [u, v, |u - v|, u * v] with u = claim vector, v = evidence vector.
The encoder is never trained, so nothing here is fitted on any split.
"""

import json
import os

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def pick_device(wanted):
    """Use MPS (Apple GPU) if asked for and available, otherwise CPU."""
    if wanted == "mps" and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name, device):
    """Load a pretrained SentenceTransformer (downloaded on first use)."""
    model = SentenceTransformer(name, device=pick_device(device))
    print(f"\nloaded {name} on {model.device} (max_seq_length {model.max_seq_length})")
    return model


def report_long_texts(model, split_name, texts):
    """Print how many texts are longer than max_seq_length tokens (they get truncated)."""
    max_len = model.max_seq_length
    # Token count includes the special start/end tokens, as during encoding.
    lengths = [len(ids) for ids in model.tokenizer(list(texts))["input_ids"]]
    n_long = sum(length > max_len for length in lengths)
    print(f"{split_name:5s} evidence texts: {len(lengths)}, longer than {max_len} tokens: "
          f"{n_long} ({100 * n_long / len(lengths):.1f}%), median length {int(np.median(lengths))}")
    return n_long / len(lengths)


def encode_cached(model, texts, cache_path, encode_cfg):
    """
    Encode a list of texts, or load the vectors from cache_path (.npy) if the
    texts saved next to it (.json) are identical.
    """
    texts = list(texts)
    texts_path = cache_path.replace(".npy", ".json")
    if os.path.exists(cache_path) and os.path.exists(texts_path):
        with open(texts_path) as f:
            if json.load(f) == texts:
                print(f"  cache hit : {cache_path}")
                return np.load(cache_path)

    print(f"  encoding  : {len(texts)} texts -> {cache_path}")
    vectors = model.encode(
        texts,
        batch_size=encode_cfg["batch_size"],
        normalize_embeddings=encode_cfg["normalize_embeddings"],
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.save(cache_path, vectors)
    with open(texts_path, "w") as f:
        json.dump(texts, f)
    return vectors


def embed_split(model, df, split_name, cache_dir, encode_cfg):
    """
    Return (U, V): one claim vector and one evidence vector per ROW of df.
    Each unique claim / abstract is encoded once, then copied to its rows.
    """
    claims = df.drop_duplicates("claim_id")
    docs = df.drop_duplicates("doc_id")

    claim_vecs = encode_cached(model, claims["claim"],
                               os.path.join(cache_dir, f"{split_name}_claims.npy"), encode_cfg)
    doc_vecs = encode_cached(model, docs["evidence"],
                             os.path.join(cache_dir, f"{split_name}_evidence.npy"), encode_cfg)

    # Map each row to the position of its claim / document in the unique lists.
    claim_pos = {cid: i for i, cid in enumerate(claims["claim_id"])}
    doc_pos = {did: i for i, did in enumerate(docs["doc_id"])}
    U = claim_vecs[df["claim_id"].map(claim_pos).to_numpy()]
    V = doc_vecs[df["doc_id"].map(doc_pos).to_numpy()]
    return U, V


def pair_features(U, V):
    """Stack [u, v, |u - v|, u * v] for every row (dense numpy array)."""
    return np.hstack([U, V, np.abs(U - V), U * V])
