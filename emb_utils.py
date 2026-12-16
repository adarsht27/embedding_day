"""Small shared helpers for the "Embeddings in a day" notebooks.

Keeping these in one module is deliberate: it is how teams keep evaluation
code identical across experiments. You will re-implement the key pieces
yourself inside the notebooks (metrics, normalisation), then compare your
version against the ones here.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np

CACHE_DIR = Path(os.environ.get("EMB_CACHE", "cache"))


# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------
def get_device() -> str:
    """Return 'cuda', 'mps' or 'cpu', whichever is available (in that order)."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int = 27) -> None:
    """Seed python, numpy and (if installed) torch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ----------------------------------------------------------------------------
# Vector helpers
# ----------------------------------------------------------------------------
def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """Scale vectors to unit length. After this, dot product == cosine similarity."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norms, eps)


def topk_cosine(queries: np.ndarray, docs: np.ndarray, k: int = 10, chunk: int = 1024):
    """Exact top-k by cosine similarity.

    Returns (indices, scores), both of shape (n_queries, k), sorted best first.
    Works in chunks of queries so the (n_queries x n_docs) score matrix never
    has to fit in memory all at once.
    """
    q = l2_normalize(queries)
    d = l2_normalize(docs)
    k = min(k, d.shape[0])
    all_idx, all_scores = [], []
    for start in range(0, q.shape[0], chunk):
        scores = q[start : start + chunk] @ d.T  # (chunk, n_docs)
        part = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]  # unsorted top-k
        part_scores = np.take_along_axis(scores, part, axis=1)
        order = np.argsort(-part_scores, axis=1)
        all_idx.append(np.take_along_axis(part, order, axis=1))
        all_scores.append(np.take_along_axis(part_scores, order, axis=1))
    return np.vstack(all_idx), np.vstack(all_scores)


# ----------------------------------------------------------------------------
# Caching: never embed the same thing twice
# ----------------------------------------------------------------------------
def _cache_key(model_id: str, texts: list[str], extra: dict) -> str:
    h = hashlib.sha1()
    h.update(model_id.encode())
    h.update(json.dumps(extra, sort_keys=True, default=str).encode())
    for t in texts:
        h.update(b"\x00")
        h.update(t.encode())
    return h.hexdigest()[:16]


def embed_cached(model, texts: list[str], label: str, model_id: str | None = None, **encode_kwargs) -> np.ndarray:
    """model.encode(texts, **encode_kwargs) with an on-disk cache.

    The cache key covers `model_id` (pass the model's name!), every encode
    argument and the exact texts, so changing any of them triggers a fresh
    computation. If you forget `model_id`, the key falls back to the class
    name, which would silently reuse vectors from a *different* model with the
    same label, so always pass it.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    model_id = str(model_id or type(model).__name__)
    key = _cache_key(model_id, list(texts), encode_kwargs)
    safe_label = "".join(c if c.isalnum() or c in "-_." else "_" for c in label)
    path = CACHE_DIR / f"{safe_label}-{key}.npy"
    if path.exists():
        return np.load(path)
    emb = model.encode(list(texts), **encode_kwargs)
    emb = np.asarray(emb)
    np.save(path, emb)
    return emb


# ----------------------------------------------------------------------------
# Data: SciFact (a small BEIR retrieval benchmark: scientific claims -> abstracts)
# ----------------------------------------------------------------------------
def load_scifact(split: str = "test"):
    """Load SciFact from the Hugging Face hub (mteb/scifact).

    Returns (corpus, queries, qrels):
      corpus  : dict doc_id -> "title text"
      queries : dict query_id -> query text (only queries that have judgements in `split`)
      qrels   : dict query_id -> {doc_id: relevance (int)}
    """
    from datasets import load_dataset

    def first_split(ds):
        return ds[next(iter(ds.keys()))] if hasattr(ds, "keys") else ds

    corpus_ds = first_split(load_dataset("mteb/scifact", "corpus"))
    queries_ds = first_split(load_dataset("mteb/scifact", "queries"))
    qrels_ds = load_dataset("mteb/scifact", "default")[split]

    corpus = {
        str(r["_id"]): f'{(r.get("title") or "").strip()} {(r.get("text") or "").strip()}'.strip()
        for r in corpus_ds
    }
    qrels: dict[str, dict[str, int]] = {}
    for r in qrels_ds:
        if int(r["score"]) > 0:
            qrels.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
    all_queries = {str(r["_id"]): r["text"] for r in queries_ds}
    queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}
    return corpus, queries, qrels


def make_subset(corpus, queries, qrels, n_queries=100, n_distractors=1000, seed=0):
    """Shrink a benchmark so that experiments with slow models stay affordable.

    Keeps `n_queries` random queries, ALL of their relevant documents, plus
    `n_distractors` random other documents. Smaller corpora make retrieval
    easier, so absolute numbers are higher than on the full corpus: use the
    subset to compare settings with each other, not to report scores.
    """
    rng = np.random.default_rng(seed)
    qids = sorted(qrels)
    chosen = [qids[i] for i in rng.choice(len(qids), size=min(n_queries, len(qids)), replace=False)]
    sub_qrels = {q: qrels[q] for q in chosen}
    needed = {d for q in chosen for d in qrels[q]}
    others = [d for d in sorted(corpus) if d not in needed]
    extra = [others[i] for i in rng.choice(len(others), size=min(n_distractors, len(others)), replace=False)]
    sub_corpus = {d: corpus[d] for d in sorted(needed | set(extra)) if d in corpus}
    sub_queries = {q: queries[q] for q in chosen}
    return sub_corpus, sub_queries, sub_qrels


# ----------------------------------------------------------------------------
# Retrieval metrics (binary or graded relevance)
# ----------------------------------------------------------------------------
def recall_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    """Fraction of the relevant documents that appear in the top k."""
    relevant = {d for d, g in rel.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    """Reciprocal rank of the first relevant document within the top k (else 0)."""
    for i, d in enumerate(ranked[:k], start=1):
        if rel.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    """Normalised discounted cumulative gain with linear gain, log2 discount."""
    dcg = sum(rel.get(d, 0) / np.log2(i + 1) for i, d in enumerate(ranked[:k], start=1))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def evaluate_rankings(rankings: dict[str, list[str]], qrels: dict[str, dict[str, int]], ks=(1, 10, 100)):
    """Score a system. Returns (mean_metrics: dict, per_query: dict[metric -> {qid: value}])."""
    per_query: dict[str, dict[str, float]] = {}
    for k in ks:
        per_query[f"recall@{k}"] = {q: recall_at_k(rankings[q], qrels[q], k) for q in qrels}
        per_query[f"ndcg@{k}"] = {q: ndcg_at_k(rankings[q], qrels[q], k) for q in qrels}
    per_query["mrr@10"] = {q: mrr_at_k(rankings[q], qrels[q], 10) for q in qrels}
    means = {m: float(np.mean(list(v.values()))) for m, v in per_query.items()}
    return means, per_query


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap confidence interval for the mean of per-query scores."""
    rng = np.random.default_rng(seed)
    v = np.asarray(list(values), dtype=float)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_pvalue(a, b, n_boot: int = 5000, seed: int = 0) -> float:
    """Two-sided paired bootstrap p-value for 'mean(a) != mean(b)' over the same queries."""
    rng = np.random.default_rng(seed)
    d = np.asarray(list(a), dtype=float) - np.asarray(list(b), dtype=float)
    boots = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return float(min(p, 1.0))
