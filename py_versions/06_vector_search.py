# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 06 · Vector search: from brute force to hybrid retrieval and reranking
# **Time: about 60 minutes.** CPU only. Parts 1 to 4 use synthetic vectors (no model needed). Parts 5 and 6 use the SciFact subset from notebook 04.
#
# You have vectors. Now: *given a query vector, find the closest vectors, quickly and accurately.*
#
# **What you will learn**
# 1. Exact search, and why it is often enough.
# 2. Approximate nearest-neighbour (ANN) indexes: **IVF**, **HNSW**, **PQ**, what every parameter does, and how to measure the trade-off between recall, speed and memory.
# 3. Metadata filtering, persistence and ids.
# 4. **Hybrid search** (BM25 + dense with reciprocal rank fusion) and **reranking** with a cross-encoder: the standard professional pipeline.

# %%
import time

import faiss
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from emb_utils import l2_normalize, set_seed

set_seed(0)
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print("faiss", faiss.__version__, "| CPU threads:", faiss.omp_get_max_threads())

# %% [markdown]
# ## 1. Exact (brute-force) search
# For a normalised query $q$ and $N$ normalised document vectors, compute all $N$ dot products and keep the top $k$. Cost: $O(N \cdot d)$ per query.
#
# | Corpus | float32 memory at d=384 | Brute-force verdict |
# |---|---|---|
# | 10,000 | 15 MB | trivially fine |
# | 1,000,000 | 1.5 GB | fine on one machine, tens of milliseconds per query with a good BLAS or GPU |
# | 100,000,000 | 150 GB | needs approximation, compression, sharding |
#
# **Rule of professionals: start with exact search.** It is correct by definition, has no parameters, and is fast enough for far more projects than people expect. Move to ANN only when measurement says you must.
#
# ### A realistic synthetic dataset
# Real embeddings are clustered (topics), not uniform noise, so we generate a Gaussian mixture: 400 topic centres, each document is a centre plus noise, then normalised. To benchmark on your own vectors later, simply replace `D` and `Q` with them.

# %%
N, DIM, N_QUERIES, N_TOPICS = 100_000, 128, 1000, 400
rng = np.random.default_rng(0)
centres = l2_normalize(rng.normal(size=(N_TOPICS, DIM)))


def sample(n):
    which = rng.integers(0, N_TOPICS, size=n)
    return l2_normalize(centres[which] + 0.35 * rng.normal(size=(n, DIM)) / np.sqrt(DIM) * 3).astype(np.float32)


D = sample(N)
Q = sample(N_QUERIES)
print("database:", D.shape, f"= {D.nbytes / 1e6:.0f} MB | queries:", Q.shape)

# %%
K = 10
t0 = time.time()
flat = faiss.IndexFlatIP(DIM)          # exact inner product; on unit vectors == cosine
flat.add(D)
build = time.time() - t0
t0 = time.time()
exact_scores, exact_ids = flat.search(Q, K)
elapsed = time.time() - t0
print(f"exact: build {build:.2f}s | {N_QUERIES} queries in {elapsed:.2f}s = {N_QUERIES / elapsed:,.0f} QPS | index size {len(faiss.serialize_index(flat)) / 1e6:.0f} MB")

# the same in plain numpy, to see there is no magic
t0 = time.time()
S = Q @ D.T
np_ids = np.argpartition(-S, K - 1, axis=1)[:, :K]
print(f"numpy: {N_QUERIES} queries in {time.time() - t0:.2f}s")
assert all(set(a) == set(b) for a, b in zip(np_ids, exact_ids)), "numpy and FAISS must agree on the exact top-k sets (up to ties)"

# %% [markdown]
# ### Exercise 6.1: measure approximation quality
# ANN results are judged against the exact ones. **Recall@k** here means: of the true top-$k$ neighbours, what fraction did the approximate search return? Implement it (order does not matter).

# %%
def ann_recall(approx_ids, exact_ids):
    """Mean over queries of |approx ∩ exact| / k."""
    ...


# %%
# Check cell
assert abs(ann_recall(exact_ids, exact_ids) - 1.0) < 1e-12
assert abs(ann_recall(np.array([[1, 2, 3, 4]]), np.array([[3, 4, 5, 6]])) - 0.5) < 1e-12
assert ann_recall(np.array([[7, 8]]), np.array([[1, 2]])) == 0.0
print("ann_recall works.")

# %% [markdown]
# ## 2. Approximate indexes
# All ANN methods trade a little **recall** (you may miss a true neighbour) for large gains in **speed** and/or **memory**. Every serious system documents all three numbers, so we write a benchmarking helper that does the same.

# %%
def benchmark(index, name, search_param_setter=None, settings=(None,), build_seconds=None):
    """Search with several parameter settings; return one row per setting."""
    rows = []
    size_mb = len(faiss.serialize_index(index)) / 1e6
    for s in settings:
        if search_param_setter is not None:
            search_param_setter(index, s)
        t0 = time.time()
        _, ids = index.search(Q, K)
        sec = time.time() - t0
        rows.append({"index": name, "setting": s, "recall@10": ann_recall(ids, exact_ids), "QPS": N_QUERIES / sec,
                     "size_MB": size_mb, "build_s": build_seconds})
    return rows


all_rows = benchmark(flat, "Flat (exact)", build_seconds=build)

# %% [markdown]
# ### 2.1 IVF: inverted file index (cluster, then search only some clusters)
# **Idea.** Cluster the database into `nlist` cells with k-means. To answer a query, find the `nprobe` nearest cell centres and scan only the vectors in those cells.
#
# | Parameter | Stage | Meaning | Guidance |
# |---|---|---|---|
# | `nlist` | build | number of clusters | FAISS guideline for under 1M vectors: between $4\sqrt{N}$ and $16\sqrt{N}$ |
# | training set | build | vectors used for k-means (`index.train`) | at least 30 to 256 per cluster; train on a representative sample |
# | `nprobe` | **search** | cells scanned per query | the main speed/recall dial: 1 is fast and inaccurate; `nlist` equals exact search |
#
# A neighbour is missed when it sits in a cell that was not probed, usually because the query lies near a cell boundary.

# %%
nlist = int(8 * np.sqrt(N))                      # about 2500 for N = 100k
t0 = time.time()
quant = faiss.IndexFlatIP(DIM)                   # the "coarse quantiser": finds the nearest cells
ivf = faiss.IndexIVFFlat(quant, DIM, nlist, faiss.METRIC_INNER_PRODUCT)
ivf.train(D)
ivf.add(D)
build_ivf = time.time() - t0
print(f"IVF nlist={nlist}: built in {build_ivf:.1f}s")
all_rows += benchmark(ivf, f"IVF{nlist},Flat", lambda ix, p: setattr(ix, "nprobe", p), settings=(1, 2, 4, 8, 16, 32, 64), build_seconds=build_ivf)

# %% [markdown]
# ### 2.2 HNSW: hierarchical navigable small world graph
# **Idea.** Link each vector to a few near neighbours, in several layers (sparse "highways" on top, dense "streets" at the bottom). Search starts at the top and greedily walks towards the query. It is the default in most vector databases because it is fast, accurate and needs no training step.
#
# | Parameter | Stage | Meaning | Trade-off |
# |---|---|---|---|
# | `M` | build | links per node (typical 16 to 64) | higher: better recall, more memory, slower build |
# | `efConstruction` | build | candidate list size while inserting (typical 100 to 400) | higher: better graph, slower build |
# | `efSearch` | **search** | candidate list size while querying (at least `k`) | the speed/recall dial |
#
# Weakness: memory (vectors **plus** the graph), and deletions are awkward in graph indexes.

# %%
t0 = time.time()
hnsw = faiss.IndexHNSWFlat(DIM, 32, faiss.METRIC_INNER_PRODUCT)       # M = 32
hnsw.hnsw.efConstruction = 128
hnsw.add(D)
build_hnsw = time.time() - t0
print(f"HNSW M=32: built in {build_hnsw:.1f}s")
all_rows += benchmark(hnsw, "HNSW32", lambda ix, p: setattr(ix.hnsw, "efSearch", p), settings=(10, 20, 40, 80, 160, 320), build_seconds=build_hnsw)

# %% [markdown]
# ### 2.3 Product quantisation (PQ): compress the vectors themselves
# **Idea.** Split each vector into `m` sub-vectors; for each sub-space learn 256 centroids (`nbits=8`); store only the *centroid id* of each piece. A 128-dimensional float32 vector (512 bytes) becomes `m` bytes, for example 16 bytes: a 32 times reduction. Distances are computed approximately from lookup tables.
#
# | Parameter | Meaning | Constraint / guidance |
# |---|---|---|
# | `m` | number of sub-vectors = bytes per code (at `nbits=8`) | must divide the dimension; more = better accuracy, more memory |
# | `nbits` | bits per sub-code | 8 is standard |
#
# PQ is nearly always combined with IVF (`IVFPQ`) and often with a **refine** step that re-ranks the best candidates using exact vectors (`IndexRefineFlat`), the same retrieve-then-rescore idea as binary quantisation in notebook 04.

# %%
t0 = time.time()
quant2 = faiss.IndexFlatIP(DIM)
ivfpq = faiss.IndexIVFPQ(quant2, DIM, nlist, 16, 8, faiss.METRIC_INNER_PRODUCT)       # m = 16 bytes per vector
ivfpq.train(D)
ivfpq.add(D)
build_pq = time.time() - t0
all_rows += benchmark(ivfpq, f"IVF{nlist},PQ16", lambda ix, p: setattr(ix, "nprobe", p), settings=(8, 32), build_seconds=build_pq)

refined = faiss.IndexRefineFlat(ivfpq, faiss.swig_ptr(D))   # keeps a copy of the exact vectors; re-ranks k_factor * k candidates found by the compressed index


def set_refine(ix, p):
    ix.k_factor = p
    ivfpq.nprobe = 32


all_rows += benchmark(refined, f"IVF{nlist},PQ16 + refine", set_refine, settings=(2, 4), build_seconds=build_pq)

# %%
bench = pd.DataFrame(all_rows)
bench["recall@10"] = bench["recall@10"].round(3)
bench["QPS"] = bench["QPS"].round(0).astype(int)
bench["size_MB"] = bench["size_MB"].round(0)
bench["build_s"] = bench["build_s"].round(1)
display(bench)

fig, ax = plt.subplots(figsize=(7, 4.5))
for name, g in bench.groupby("index"):
    ax.plot(g["recall@10"], g["QPS"], marker="o", label=name)
ax.set_xlabel("recall@10 (higher is better)")
ax.set_ylabel("queries per second (higher is better)")
ax.set_yscale("log")
ax.legend(fontsize=8)
ax.set_title("The ANN trade-off curve: look for the upper-right corner")
plt.show()

# %% [markdown]
# **How professionals read this chart.** Pick the **target recall** first (for example 0.95 to 0.99, based on how much missing neighbours hurts your end metric), then choose the index and setting with the best throughput or smallest memory *at that recall*. Public benchmarks (ANN-Benchmarks, link in `REFERENCES.md`) present results as exactly this kind of curve.
#
# ### Exercise 6.2: choose a configuration
# From `bench`, find the row with the highest QPS among those with recall@10 of at least 0.95 (if none reaches it, take the best recall). Write a two-sentence recommendation that mentions memory, build time and what you would re-measure with your real embeddings.

# %%
best = ...
best

# %% [markdown]
# ### Choosing an index: rules of thumb
#
# | Situation | Typical choice |
# |---|---|
# | up to about 1M vectors, RAM available | `Flat` (exact), or `HNSW` if latency matters |
# | millions, RAM available, high recall needed | `HNSW` |
# | tens to hundreds of millions, memory is the constraint | `IVF` + `PQ` (+ refine), or disk-based indexes |
# | frequent inserts and deletes | an index or database designed for updates (HNSW with soft deletes, IVF with periodic rebuilds); plan a rebuild schedule |
# | strong metadata filters | a vector database with *filtered* ANN, see section 3 |
#
# The FAISS wiki page "Guidelines to choose an index" (link in `REFERENCES.md`) is the canonical reference, and `faiss.index_factory(d, "IVF4096,PQ16", faiss.METRIC_INNER_PRODUCT)` builds any of these from a short string.

# %% [markdown]
# ## 3. Ids, persistence and filtering
# **Ids.** FAISS indexes return *row positions*, not your document ids. Keep an array that maps row to id, or wrap with `IndexIDMap` to store your own 64-bit ids.
#
# **Persistence.** `faiss.write_index(index, path)` and `faiss.read_index(path)`. Store the manifest from notebook 05 beside it.
#
# **Metadata filtering** ("only documents from 2025, in German, owned by team X") is where naive designs break:
#
# | Strategy | How | Failure mode |
# |---|---|---|
# | **Post-filter** | fetch top `k × overfetch`, drop non-matching | a restrictive filter leaves you with fewer than `k` (or zero) results |
# | **Pre-filter** | restrict the candidate set first, then search it | brute force over a small subset is fine, but ANN structures need filter-aware traversal |
# | **Filtered ANN** (in vector databases) | the graph or cells are traversed with the filter applied | what Qdrant, Weaviate, Milvus, pgvector (with caveats) and others implement; check how they behave with very selective filters |
#
# The experiment below shows the post-filter failure.

# %%
n_cat = 100
category = rng.integers(0, n_cat, size=N)           # each document belongs to one of 100 categories (about 1% each)
target_cat = 7
allowed = np.where(category == target_cat)[0]
print(f"filter keeps {len(allowed)} of {N} documents ({len(allowed) / N:.1%})")

# ground truth: exact search restricted to allowed documents
S_allowed = Q @ D[allowed].T
truth = allowed[np.argsort(-S_allowed, axis=1)[:, :K]]

hnsw.hnsw.efSearch = 80
for overfetch in (1, 10, 50, 200):
    _, ids = hnsw.search(Q, K * overfetch)
    got = []
    for row in ids:
        kept = [i for i in row if category[i] == target_cat][:K]
        got.append(kept)
    n_results = np.mean([len(g) for g in got])
    rec = np.mean([len(set(g) & set(t)) / K for g, t in zip(got, truth)])
    print(f"overfetch x{overfetch:<4d}: mean results returned = {n_results:5.2f} of {K}, recall vs filtered truth = {rec:.2f}")

# %% [markdown]
# With a 1% filter, post-filtering needs a large overfetch (which costs latency) to return anything. This is why filter support is one of the **first** things to check when choosing a vector database.

# %% [markdown]
# ## 4. The vector database landscape (qualitative)
# A vector database wraps an ANN index with persistence, ids, metadata filtering, updates and deletes, replication and an API. Common options, grouped by how you meet them:
#
# | Kind | Examples | Pick it when |
# |---|---|---|
# | Libraries | FAISS, hnswlib, ScaNN, usearch | you control the whole stack, a single machine is enough, you want maximum speed per core |
# | Extensions to a database you already run | pgvector (PostgreSQL), Elasticsearch / OpenSearch dense vectors, SQLite and DuckDB extensions | you want one system for metadata, text search and vectors, and your scale is moderate |
# | Dedicated vector databases | Qdrant, Weaviate, Milvus, Chroma, LanceDB, Pinecone (managed) | you need filtered ANN at scale, many writes, hybrid search and operations features out of the box |
#
# **Questions that matter more than benchmarks:** How does it filter? How does it do hybrid (sparse + dense)? What happens on update and delete? How does it persist and back up? How does it scale (shards, replicas) and what does that cost? Can you export your vectors? Features and numbers change quickly, so verify against current documentation and test on your own data.

# %% [markdown]
# ## 5. Hybrid search: BM25 + dense, fused with RRF
# Dense and sparse retrieval fail in **different** ways. Dense models find paraphrases but can miss exact identifiers, rare names and numbers; BM25 nails exact terms but misses synonyms. Running both and merging their ranked lists is consistently one of the cheapest big wins in retrieval.
#
# **BM25** is the sparse scoring function behind most search engines (a refinement of TF-IDF):
# $$\text{score}(q, d) = \sum_{t \in q} \text{idf}(t)\cdot \frac{f(t,d)\,(k_1 + 1)}{f(t,d) + k_1\left(1 - b + b\,\frac{|d|}{\text{avgdl}}\right)}$$
#
# | Parameter | Meaning | Typical |
# |---|---|---|
# | `k1` | term-frequency saturation: how quickly repeating a word stops helping | 1.2 to 2.0 |
# | `b` | document-length normalisation (0 none, 1 full) | 0.75 |
#
# **Fusing two ranked lists.** Scores from BM25 and cosine live on different scales, so adding them directly is fragile. **Reciprocal rank fusion (RRF)** (Cormack et al., 2009) uses only *ranks*:
# $$\text{RRF}(d) = \sum_{r \in \text{rankers}} \frac{1}{k + \text{rank}_r(d)}, \qquad k = 60 \text{ (the conventional constant)}.$$
#
# ### Exercise 6.3: implement RRF

# %%
def rrf(rankings, k=60, top=None):
    """rankings: list of ranked lists of ids (best first). Return fused ranked list of ids."""
    ...


# %%
# Check cell
fused = rrf([["a", "b", "c"], ["c", "a", "d"]], k=60)
assert fused[0] == "a", "a is ranked 1st and 2nd; c is 3rd and 1st; a should win"
scores = {"a": 1 / 61 + 1 / 62, "c": 1 / 63 + 1 / 61, "b": 1 / 62, "d": 1 / 63}
assert fused == sorted(scores, key=scores.get, reverse=True), fused
assert rrf([["a", "b"], ["b", "a"]], top=1) in (["a"], ["b"])
print("rrf works:", fused)

# %% [markdown]
# Now the real comparison on SciFact (scientific claims retrieving paper abstracts, where *both* exact terminology and paraphrase matter). Same subset recipe as notebook 04, with the same small model.

# %%
import re

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from emb_utils import embed_cached, evaluate_rankings, get_device, load_scifact, make_subset, topk_cosine

DEVICE = get_device()
corpus_full, queries_full, qrels_full = load_scifact("test")
if DEVICE == "cpu":
    N_Q, N_DIST = 60, 300
else:
    N_Q, N_DIST = 150, 2000
corpus, queries, qrels = make_subset(corpus_full, queries_full, qrels_full, n_queries=N_Q, n_distractors=N_DIST, seed=0)
doc_ids, query_ids = list(corpus), list(queries)
doc_texts, query_texts = [corpus[d] for d in doc_ids], [queries[q] for q in query_ids]

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME, device=DEVICE)
model.max_seq_length = 256
Dm = embed_cached(model, doc_texts, "sf6-docs", model_id=MODEL_NAME, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
Qm = embed_cached(model, query_texts, "sf6-queries", model_id=MODEL_NAME, normalize_embeddings=True, batch_size=32)
print(f"{len(query_ids)} queries, {len(doc_ids)} documents")

# %%
tokenise = lambda text: re.findall(r"\w+", text.lower())
bm25 = BM25Okapi([tokenise(t) for t in doc_texts], k1=1.5, b=0.75)

TOP = 100
bm25_rank, dense_rank = {}, {}
dense_idx, _ = topk_cosine(Qm, Dm, k=TOP)
for i, q in enumerate(query_ids):
    scores = bm25.get_scores(tokenise(query_texts[i]))
    bm25_rank[q] = [doc_ids[j] for j in np.argsort(-scores)[:TOP]]
    dense_rank[q] = [doc_ids[j] for j in dense_idx[i]]
hybrid_rank = {q: rrf([bm25_rank[q], dense_rank[q]], k=60, top=TOP) for q in query_ids}

rows = {}
for name, rk in [("BM25", bm25_rank), ("dense (MiniLM)", dense_rank), ("hybrid RRF", hybrid_rank)]:
    means, _ = evaluate_rankings(rk, qrels, ks=(10, 100))
    rows[name] = {m: round(means[m], 3) for m in ["ndcg@10", "recall@10", "recall@100"]}
pd.DataFrame(rows).T

# %% [markdown]
# **Read it carefully.** Which single retriever is stronger on *this* data? Does fusion beat both? (A common finding: BM25 is a strong baseline on scientific text, and the hybrid is at least as good as the better of the two.) Conclusions from 60 queries are shaky: notebook 07 attaches confidence intervals to claims like this.

# %% [markdown]
# ## 6. Reranking with a cross-encoder
# A **bi-encoder** (everything so far) embeds query and document *separately*, which is why vectors can be pre-computed and indexed. A **cross-encoder** reads the query and the document **together** in one transformer pass and outputs a single relevance score. It sees the interaction between the words of both texts, so it is substantially more accurate, but it cannot be pre-computed: it costs one forward pass per (query, candidate) pair.
#
# The professional pattern is therefore two stages:
# ```
# 1M documents ──[fast retrieval: dense + BM25]──▶ top 50 to 200 ──[cross-encoder rerank]──▶ top 10
# ```
# Quality gets close to cross-encoding everything, at the cost of only 50 to 200 pair evaluations per query.
#
# | Parameter | Meaning | Guidance |
# |---|---|---|
# | candidates to rerank (`top_k_retrieve`) | how deep stage 1 goes | bigger raises the recall ceiling but costs latency linearly; typical 50 to 200 |
# | `max_length` of the reranker | pair length limit | long documents are truncated, so chunk |
# | model | MS MARCO MiniLM rerankers are small and fast; larger rerankers (BGE, Qwen3 families) are slower and stronger | choose with your latency budget |

# %%
from sentence_transformers import CrossEncoder

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
ce = CrossEncoder(RERANK_MODEL, device=DEVICE)

CANDIDATES = 50
rerank_rank = {}
t0 = time.time()
for i, q in enumerate(query_ids):
    cand = hybrid_rank[q][:CANDIDATES]
    ranked = ce.rank(query_texts[i], [corpus[d] for d in cand], top_k=TOP)         # list of {"corpus_id": position in cand, "score": float}
    rerank_rank[q] = [cand[r["corpus_id"]] for r in ranked]
print(f"reranked {len(query_ids)} queries x {CANDIDATES} candidates in {time.time() - t0:.1f}s")

rows["hybrid + rerank"] = {m: round(evaluate_rankings(rerank_rank, qrels, ks=(10, 100))[0][m], 3) for m in ["ndcg@10", "recall@10", "recall@100"]}
pd.DataFrame(rows).T

# %% [markdown]
# Reranking can only reorder what stage 1 retrieved, so **recall@100 is a ceiling** that it cannot raise (here the reranked list only contains 50 documents, so only compare `recall@10` and `ndcg@10`).
#
# ### In practice
# - The default production stack for search and RAG in 2026: **chunking → dense + BM25 → RRF → cross-encoder rerank → (LLM)**. Each stage is independently measurable, so you can find the weakest one.
# - Evaluate retrieval *separately* from generation. If recall@50 is poor, no reranker or prompt will save the answer.
# - Latency budget example: embed query 10 ms, ANN 5 ms, BM25 5 ms, rerank 50 pairs 50 to 200 ms on CPU. Measure your own.
# - Learned sparse models (SPLADE and relatives, supported by `SparseEncoder` in sentence-transformers v5 and later) and late-interaction models (ColBERT-style, `MultiVectorEncoder` in v6) are the next steps up when this stack plateaus.

# %% [markdown]
# ## Summary
# - Start exact. Add ANN only with a measured reason, and judge it by the recall/QPS/memory trade-off at your target recall.
# - IVF: `nlist` and `nprobe`. HNSW: `M`, `efConstruction`, `efSearch`. PQ: `m` and refine.
# - Filters and updates decide the database choice more than raw speed does.
# - Hybrid (BM25 + dense with RRF) then rerank is the standard pipeline.
#
# **Next:** notebook 07 turns "it seems better" into a measured, defensible claim.

# %% [markdown]
# ## Solutions
#
# **6.1**
# ```python
# def ann_recall(approx_ids, exact_ids):
#     return float(np.mean([len(set(a) & set(e)) / len(e) for a, e in zip(approx_ids, exact_ids)]))
# ```
#
# **6.2**
# ```python
# ok = bench[bench["recall@10"] >= 0.95]
# best = ok.sort_values("QPS", ascending=False).head(1) if len(ok) else bench.sort_values("recall@10", ascending=False).head(1)
# ```
#
# **6.3**
# ```python
# def rrf(rankings, k=60, top=None):
#     scores = {}
#     for ranking in rankings:
#         for rank, doc in enumerate(ranking, start=1):
#             scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
#     fused = sorted(scores, key=scores.get, reverse=True)
#     return fused[:top] if top else fused
# ```
