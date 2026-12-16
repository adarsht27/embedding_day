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
# # 05 · Working with embeddings you did not train
# **Time: about 60 minutes.** CPU is fine. Downloads GloVe vectors (about 130 MB), the 20 Newsgroups text corpus and the small model from notebook 03.
#
# Once you have vectors, most of the work is *looking at them critically*. This notebook is the toolkit professionals use every week:
#
# 1. **Static vectors**: analogies, neighbours, and what they reveal about the training data.
# 2. **Sentence vectors**: clustering and visualising a corpus.
# 3. **Using embeddings as features**: linear probes, few-label learning, zero-shot classification.
# 4. **Diagnostics**: anisotropy, effective dimension, hubness, near-duplicates.
# 5. **Storing embeddings** so that they stay reproducible.

# %%
import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import train_test_split

from emb_utils import embed_cached, get_device, l2_normalize, set_seed, topk_cosine

set_seed(42)
DEVICE = get_device()
np.set_printoptions(precision=3, suppress=True, linewidth=120)
warnings.filterwarnings("ignore", category=FutureWarning, module="umap")      # UMAP announces a future default change; harmless here

# %% [markdown]
# ## 1. Static embeddings: GloVe
# **GloVe** (Pennington et al., 2014) is trained on global word co-occurrence counts rather than a sliding prediction task, but it behaves like word2vec for our purposes. We load 100-dimensional vectors trained on Wikipedia and Gigaword (about 400,000 words).

# %%
import gensim.downloader as api

glove = api.load("glove-wiki-gigaword-100")           # a gensim KeyedVectors object
print(type(glove).__name__, "| vocabulary:", len(glove), "| dimension:", glove.vector_size)
print("first words (ordered by frequency):", glove.index_to_key[:12])

# %%
print(glove.most_similar("python", topn=6))
print(glove.most_similar("berlin", topn=6))
print("similarity(coffee, tea)   =", round(float(glove.similarity("coffee", "tea")), 3))
print("similarity(coffee, laptop) =", round(float(glove.similarity("coffee", "laptop")), 3))
print("odd one out:", glove.doesnt_match(["breakfast", "lunch", "dinner", "keyboard"]))

# %% [markdown]
# ### Analogies: arithmetic on meaning
# The famous example: $\vec{king} - \vec{man} + \vec{woman} \approx \vec{queen}$. In general "a is to b as c is to ?" is solved by finding the word whose vector is closest (by cosine) to $\vec b - \vec a + \vec c$, **excluding the three query words themselves** (otherwise the answer is usually just "king" or "woman" again, since they are the nearest vectors to the sum).
#
# ### Exercise 5.1: implement `analogy`
# Use normalised vectors for all words, build the target, rank all words by cosine, skip the inputs, return the top `k`.

# %%
V = glove.vectors / np.linalg.norm(glove.vectors, axis=1, keepdims=True)       # all word vectors, unit length


def analogy(a, b, c, k=3):
    """a is to b as c is to ?  -> list of (word, cosine)"""
    ...


# %%
# Check cell
res = analogy("man", "king", "woman", k=3)
print(res)
assert "queen" in [w for w, _ in res], "king - man + woman should put 'queen' in the top 3"
assert all(w not in {"man", "king", "woman"} for w, _ in res), "input words must be excluded"
ref = [w for w, _ in glove.most_similar(positive=["king", "woman"], negative=["man"], topn=3)]
print("gensim agrees on the top answer:", res[0][0] == ref[0])

# %%
for a, b, c in [("france", "paris", "germany"), ("walk", "walked", "swim"), ("good", "better", "bad"), ("japan", "tokyo", "italy"),
                ("doctor", "hospital", "teacher")]:
    print(f"{a}:{b} :: {c}:?  ->", analogy(a, b, c, k=3))

# %% [markdown]
# Some work beautifully (capitals, tenses), some do not (the last one is a looser relation). **Treat analogies as a demonstration that some relations are encoded as roughly linear directions, not as a reliable reasoning engine.**
#
# ### Embeddings inherit the biases of their training data
# If a corpus pairs certain professions with one gender more often, that is geometry too. A simple audit projects words onto a "gender direction" built from word pairs. This is a *measurement of the corpus*, and exactly the kind of check professionals run before putting embeddings into a ranking or hiring pipeline.

# %%
direction = glove["she"] - glove["he"]
direction /= np.linalg.norm(direction)
professions = ["nurse", "engineer", "teacher", "programmer", "receptionist", "surgeon", "librarian", "mechanic", "secretary", "scientist"]
proj = pd.Series({p: float(glove[p] / np.linalg.norm(glove[p]) @ direction) for p in professions}).sort_values()
print("projection on the she-minus-he direction (positive = closer to 'she'):")
print(proj.round(3).to_string())

# %% [markdown]
# **What to do about it** is a design question (debias the vectors, debias downstream decisions, or avoid the use), but *measuring* it is the non-negotiable first step. The same applies to sentence encoders: probe them with minimal pairs that differ only in a sensitive attribute and compare scores.

# %% [markdown]
# ## 2. Sentence embeddings of a real corpus: clustering and visualisation
# We use four topics of the 20 Newsgroups dataset, 150 posts each, with headers, signatures and quoted replies removed (otherwise the model just reads email addresses).

# %%
from sklearn.datasets import fetch_20newsgroups

CATS = ["rec.sport.hockey", "sci.space", "comp.graphics", "talk.religion.misc"]
raw = fetch_20newsgroups(subset="all", categories=CATS, remove=("headers", "footers", "quotes"))
texts, labels = [], []
for c in range(len(CATS)):
    docs = [t.strip() for t, y in zip(raw.data, raw.target) if y == c and len(t.split()) >= 20][:150]
    texts += docs
    labels += [c] * len(docs)
labels = np.array(labels)
label_names = [raw.target_names[i] for i in range(len(CATS))]
print(len(texts), "documents; classes:", dict(zip(label_names, np.bincount(labels))))
print("example:", texts[0][:200].replace("\n", " "), "...")

# %%
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME, device=DEVICE)
E = embed_cached(model, texts, "news600", model_id=MODEL_NAME, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
print("embeddings:", E.shape)

# %% [markdown]
# ### Visualising high-dimensional vectors
# We squash 384 dimensions into 2 to *look*. **Every projection lies somewhere.** The three standard tools:
#
# | Method | Preserves | Key parameters | Warnings |
# |---|---|---|---|
# | **PCA** | global linear structure (directions of largest variance) | `n_components` | fast, deterministic, often shows little cluster structure for text |
# | **t-SNE** | local neighbourhoods | `perplexity` (about 5 to 50, roughly "how many neighbours matter"), `learning_rate="auto"`, `init="pca"`, `max_iter`, `metric` | distances *between* clusters and cluster sizes are not meaningful; results vary with perplexity |
# | **UMAP** | local structure plus some global structure | `n_neighbors` (default 15; smaller = more local), `min_dist` (default 0.1; smaller = tighter clumps), `n_components`, `metric`, `random_state` | also distorts global layout; fixing `random_state` makes it deterministic but single-threaded |
#
# Rules of professionals: use projections to *generate hypotheses*, confirm with numbers (cluster metrics, nearest neighbours, labelled evaluation), and never read meaning into the empty space between clusters.

# %%
import umap

p2 = PCA(n_components=2, random_state=0).fit_transform(E)
t2 = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", metric="cosine", max_iter=1000, random_state=0).fit_transform(E)
u2 = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=0).fit_transform(E)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (name, Z) in zip(axes, [("PCA", p2), ("t-SNE", t2), ("UMAP", u2)]):
    for c, cname in enumerate(label_names):
        ax.scatter(Z[labels == c, 0], Z[labels == c, 1], s=10, label=cname, alpha=0.7)
    ax.set_title(name)
    ax.set_xticks([])
    ax.set_yticks([])
axes[0].legend(fontsize=8, loc="best")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Clustering without labels
# **K-means** needs the number of clusters in advance; **HDBSCAN** finds dense regions, decides the number itself, and labels outliers as noise (-1). Run density clustering on a *reduced* space (it works poorly in hundreds of dimensions), but compute the quality metrics against the labels, which we are only using to evaluate.
#
# | Algorithm | Key parameters | Notes |
# |---|---|---|
# | `KMeans` | `n_clusters`, `n_init` (restarts; use `"auto"`), `init="k-means++"` | assumes roughly round clusters of similar size; on unit vectors it is spherical k-means in spirit |
# | `HDBSCAN` | `min_cluster_size` (smallest group you care about), `min_samples` (how conservative: larger = more noise points), `metric` | no need to specify k; can leave many points unclustered |
# | UMAP before clustering | `n_components` 5 to 15, `n_neighbors` | standard recipe for topic discovery |

# %%
km = KMeans(n_clusters=4, n_init="auto", random_state=0).fit(E)
print(f"KMeans   ARI={adjusted_rand_score(labels, km.labels_):.3f}  NMI={normalized_mutual_info_score(labels, km.labels_):.3f}")

u5 = umap.UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=0).fit_transform(E)
hd = HDBSCAN(min_cluster_size=15).fit(u5)
n_clusters = len(set(hd.labels_)) - (1 if -1 in hd.labels_ else 0)
print(f"HDBSCAN  clusters={n_clusters}  noise={np.mean(hd.labels_ == -1):.0%}  ARI={adjusted_rand_score(labels, hd.labels_):.3f}  NMI={normalized_mutual_info_score(labels, hd.labels_):.3f}")
print()
print(pd.crosstab(pd.Series(km.labels_, name="k-means cluster"), pd.Series([label_names[i] for i in labels], name="true topic")))

# %% [markdown]
# ARI (adjusted Rand index) is 0 for random assignments and 1 for perfect agreement; NMI is the normalised mutual information. Neither requires the cluster ids to match the label ids.
#
# ### Naming clusters
# Embeddings cluster; they do not name. A cheap, robust trick: for each cluster, list the words that are most distinctive (highest TF-IDF over the cluster's concatenated text).

# %%
def cluster_keywords(texts, assignments, top=8):
    ids = sorted(set(assignments) - {-1})
    docs = [" ".join(t for t, a in zip(texts, assignments) if a == i) for i in ids]
    vec = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, sublinear_tf=True)
    X = vec.fit_transform(docs)
    terms = np.array(vec.get_feature_names_out())
    return {i: terms[np.argsort(-X[r].toarray().ravel())[:top]].tolist() for r, i in enumerate(ids)}


for cid, words in cluster_keywords(texts, km.labels_).items():
    print(f"cluster {cid}: {', '.join(words)}")

# %% [markdown]
# ## 3. Embeddings as features
# ### The linear probe
# The cleanest way to ask "does this embedding contain information about X?" is to train a *simple* classifier (logistic regression) on frozen vectors. If a linear model succeeds with few labels, the information is easily accessible. Compare with a TF-IDF baseline, which needs the model to learn from words directly.
#
# | `LogisticRegression` parameter | Meaning | Guidance |
# |---|---|---|
# | `C` | inverse regularisation strength (larger = weaker regularisation) | tune on validation data; 1 to 100 is a typical range for normalised embeddings |
# | `max_iter` | optimiser iterations | raise if you see a convergence warning |
# | `penalty`, `solver` | regulariser and optimiser | defaults are fine |
# | `class_weight` | `"balanced"` for skewed classes | |
#
# ### Exercise 5.2: a learning curve
# Write `learning_curve(X, y, sizes, n_repeats, C)` that, for each training-set size in `sizes`, repeatedly (a) holds out a fixed random test set of 200 examples, (b) draws a stratified training subset of that size from the rest, (c) fits `LogisticRegression(C=C, max_iter=2000)`, (d) records test accuracy. Return a dict mapping size to mean accuracy.

# %%
def learning_curve(X, y, sizes, n_repeats=5, C=10.0, seed=0):
    rng = np.random.default_rng(seed)
    scores = {s: [] for s in sizes}
    for _ in range(n_repeats):
        perm = rng.permutation(len(y))
        test_idx, pool_idx = perm[:200], perm[200:]
        for s in sizes:
            ...
    return {s: float(np.mean(v)) for s, v in scores.items()}


# %%
# Check cell: a trivially separable problem must be solved with 100% at any size
_X = np.vstack([np.random.default_rng(0).normal(5, 0.1, (150, 3)), np.random.default_rng(1).normal(-5, 0.1, (150, 3))])
_y = np.array([0] * 150 + [1] * 150)
_lc = learning_curve(_X, _y, sizes=[4, 10], n_repeats=2)
assert all(v > 0.99 for v in _lc.values()), _lc
print("learning_curve works.")

# %%
tfidf_X = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2).fit_transform(texts)    # vocabulary built without labels
sizes = [8, 16, 32, 64, 128, 256]
curve_emb = learning_curve(E, labels, sizes)
curve_tfidf = learning_curve(tfidf_X, labels, sizes)
pd.DataFrame({"embeddings (MiniLM)": curve_emb, "TF-IDF": curve_tfidf}).round(3)

# %% [markdown]
# Read the table from the top: with very few labelled examples, a good embedding often wins clearly, and the gap closes as labelled data grows. That "few-shot" advantage is the practical reason embeddings are used as features everywhere (support-ticket routing, content tagging, spam detection).
#
# ### Zero-shot classification with label descriptions
# With **no** labelled examples at all, embed the *names or descriptions* of the classes and assign each document to the nearest one. Quality depends heavily on how you phrase the descriptions.
#
# ### Exercise 5.3: zero-shot classifier
# Implement `zero_shot(E_docs, E_labels)` returning the predicted class index per document, then write *two* different sets of label descriptions and compare accuracy.

# %%
def zero_shot(E_docs, E_labels):
    ...


# %%
# Check cell
_d = np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]])
_l = np.array([[1.0, 0.0], [0.0, 1.0]])
assert zero_shot(_d, _l).tolist() == [0, 1, 0]
print("zero_shot works.")

# %%
variants = {
    "plain names": ["hockey", "space", "computer graphics", "religion"],
    "descriptions": ["a message about an ice hockey game, players, teams or the NHL",
                     "a message about space, NASA, rockets, satellites or astronomy",
                     "a message about computer graphics, image formats, rendering or 3D software",
                     "a message about religion, God, faith, beliefs or the Bible"],
}
for name, desc in variants.items():
    pred = zero_shot(E, model.encode(desc, normalize_embeddings=True))
    print(f"{name:13s} accuracy = {(pred == labels).mean():.3f}")

# %% [markdown]
# ## 4. Diagnostics: is my embedding space healthy?
#
# ### 4.1 Anisotropy: do vectors fill the space, or crowd into a cone?
# If unrelated texts already have a high cosine, the space is **anisotropic**: all vectors share a large common component. Consequences: similarity scores are compressed into a narrow range (poor thresholds), and a few dominant directions swamp the signal. A simple remedy is **centring**: subtract the corpus mean vector and re-normalise.

# %%
def mean_pairwise_cosine(M, n_pairs=20000, seed=0):
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(M), n_pairs), rng.integers(0, len(M), n_pairs)
    keep = i != j
    return float((M[i[keep]] * M[j[keep]]).sum(axis=1).mean())


E_c = l2_normalize(E - E.mean(axis=0, keepdims=True))
print(f"mean cosine of random pairs (raw)     : {mean_pairwise_cosine(E):.3f}")
print(f"mean cosine of random pairs (centred) : {mean_pairwise_cosine(E_c):.3f}")
print(f"norm of the mean vector (raw unit vectors): {np.linalg.norm(E.mean(axis=0)):.3f}   <- 0 would be perfectly spread out, 1 a single point")

# %% [markdown]
# ### 4.2 Effective dimensionality
# Your vectors have 384 coordinates, but how many *independent directions* are used? The **participation ratio** of the PCA variance spectrum, $\left(\sum \lambda_i\right)^2 / \sum \lambda_i^2$, gives a smooth estimate.

# %%
def effective_rank(M):
    s = np.linalg.svd(M - M.mean(axis=0), compute_uv=False) ** 2
    return float(s.sum() ** 2 / (s ** 2).sum())


pca = PCA().fit(E)
cum = np.cumsum(pca.explained_variance_ratio_)
print(f"nominal dimension: {E.shape[1]} | participation ratio: {effective_rank(E):.1f} | components for 90% variance: {int(np.searchsorted(cum, 0.9) + 1)}")
plt.plot(cum[:150])
plt.axhline(0.9, color="grey", ls="--")
plt.xlabel("principal components")
plt.ylabel("cumulative explained variance")
plt.show()

# %% [markdown]
# Only a fraction of the nominal dimensions carry most of the variance **on this corpus** (a narrow-topic corpus uses fewer directions than the model can express). That is one reason Matryoshka truncation (notebook 04) works so well, and why PCA to 128 dimensions often costs little.
#
# ### 4.3 Hubness
# In high dimensions some points become **hubs**: they appear in the nearest-neighbour lists of a disproportionate number of other points. Hubs pollute retrieval (they show up for unrelated queries) and are common when vectors are anisotropic.
#
# ### Exercise 5.4: k-occurrence
# For each document, count how many *other* documents have it among their top-`k` neighbours (excluding self). Then measure the skewness of that count distribution: a large positive skew means a few hubs dominate.

# %%
def k_occurrence(M, k=10):
    idx, _ = topk_cosine(M, M, k=k + 1)
    counts = np.zeros(len(M), dtype=int)
    for i, row in enumerate(idx):
        ...
    return counts


# %%
# Check cell
_cnt = k_occurrence(E, k=10)
assert _cnt.sum() == len(E) * 10, "every document contributes exactly k neighbour slots"
print("k_occurrence works. Total slots:", _cnt.sum())

# %%
for name, M in [("raw", E), ("centred", E_c)]:
    c = k_occurrence(M, 10)
    print(f"{name:8s} skewness={skew(c):5.2f} | max count={c.max():3d} | docs never retrieved={(c == 0).mean():.0%}")
hub = int(np.argmax(k_occurrence(E, 10)))
print("\nBiggest hub document:", texts[hub][:200].replace("\n", " "))

# %% [markdown]
# ### 4.4 What does a similarity score *mean*? Calibrate by looking
# Never pick a "duplicate threshold" from intuition. Pull real pairs at different similarity levels and read them.

# %%
S = E @ E.T
iu = np.triu_indices(len(E), k=1)
sims = S[iu]
rng = np.random.default_rng(0)
for lo, hi in [(0.95, 1.01), (0.85, 0.95), (0.7, 0.85), (0.5, 0.7), (0.3, 0.5)]:
    pool = np.where((sims >= lo) & (sims < hi))[0]
    print(f"\n=== cosine in [{lo}, {min(hi, 1.0)}) : {len(pool)} pairs ===")
    for p in rng.choice(pool, size=min(2, len(pool)), replace=False) if len(pool) else []:
        i, j = iu[0][p], iu[1][p]
        print(f"  {sims[p]:.2f} | A: {texts[i][:110]!r}\n       | B: {texts[j][:110]!r}")

# %% [markdown]
# Do the same on your own data before you set any threshold, and then validate the threshold with labelled pairs (notebook 07).
#
# ## 5. Storing embeddings so they stay usable
# A bare `.npy` file of floats is a trap: in six months nobody will know which model, prompt or normalisation produced it. Save vectors **with a manifest**.

# %%
def save_embeddings(folder, ids, emb, *, model_name, revision=None, prompt=None, normalised=True, max_seq_length=None, extra=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    emb = np.asarray(emb)
    assert len(ids) == len(emb), "ids and vectors must align"
    np.save(folder / "embeddings.npy", emb)
    pd.DataFrame({"id": list(ids)}).to_parquet(folder / "ids.parquet")
    manifest = {"model_name": model_name, "revision": revision, "prompt": prompt, "normalised": normalised, "max_seq_length": max_seq_length,
                "n": int(emb.shape[0]), "dim": int(emb.shape[1]), "dtype": str(emb.dtype), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **(extra or {})}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_embeddings(folder, mmap=True):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    emb = np.load(folder / "embeddings.npy", mmap_mode="r" if mmap else None)       # memory-map: no need to load it all into RAM
    ids = pd.read_parquet(folder / "ids.parquet")["id"].tolist()
    assert emb.shape == (manifest["n"], manifest["dim"]) and len(ids) == manifest["n"], "files do not match the manifest"
    if manifest["normalised"]:
        sample = np.asarray(emb[: min(100, len(emb))], dtype=np.float32)
        assert np.allclose(np.linalg.norm(sample, axis=1), 1.0, atol=1e-2), "manifest says normalised but vectors are not"
    return ids, emb, manifest


m = save_embeddings("cache/news600_store", [f"doc{i}" for i in range(len(E))], E, model_name=MODEL_NAME, max_seq_length=model.max_seq_length)
ids_back, E_back, m_back = load_embeddings("cache/news600_store")
print(json.dumps(m_back, indent=2))
print("round trip identical:", np.array_equal(E, np.asarray(E_back)))

# %% [markdown]
# ### Storage notes
# - **float16 on disk** halves the size and is usually harmless for retrieval; convert to float32 for computation. Verify with an evaluation, as always.
# - **Memory-mapping** (`mmap_mode="r"`) lets you search arrays larger than RAM, slowly. For serious scale you use an index (notebook 06).
# - **Parquet/Arrow** is the usual home for vectors plus metadata (ids, source, timestamp, chunk position, model version); vector databases store the same fields.
# - **Never mix models** in one array or index. Put the model name and revision in the manifest *and* in the index name.
#
# ### In practice
# - Most "mysterious retrieval regressions" are an index built with model A and queried with model B, a missing prompt, or normalisation applied on one side only. A manifest check at load time catches all three.
# - Plot your embeddings (UMAP) **coloured by metadata** (source, date, language, length). Unexpected structure (clusters by file type, language or boilerplate) shows data-quality problems long before a metric does.

# %% [markdown]
# ## Summary
# - Static vectors encode relations as directions but also inherit corpus bias; audit before use.
# - Project to look, cluster to group, TF-IDF to name, metrics to confirm.
# - A linear probe tells you what the vectors contain; few-label and zero-shot classifiers are the cheapest large wins.
# - Diagnose spaces with anisotropy, effective rank and hubness; calibrate thresholds by reading real pairs.
# - Store vectors with a manifest.
#
# **Next:** notebook 06 makes search fast: indexes, approximate nearest neighbours, hybrid search and reranking.

# %% [markdown]
# ## Solutions
#
# **5.1**
# ```python
# def analogy(a, b, c, k=3):
#     target = glove[b] / np.linalg.norm(glove[b]) - glove[a] / np.linalg.norm(glove[a]) + glove[c] / np.linalg.norm(glove[c])
#     target /= np.linalg.norm(target)
#     scores = V @ target
#     banned = {glove.key_to_index[w] for w in (a, b, c)}
#     out = []
#     for i in np.argsort(-scores):
#         if int(i) not in banned:
#             out.append((glove.index_to_key[i], float(scores[i])))
#         if len(out) == k:
#             break
#     return out
# ```
#
# **5.2 inside the loop**
# ```python
# train_idx, _ = train_test_split(pool_idx, train_size=s, stratify=y[pool_idx], random_state=int(rng.integers(1_000_000)))
# clf = LogisticRegression(C=C, max_iter=2000).fit(X[train_idx], y[train_idx])
# scores[s].append(clf.score(X[test_idx], y[test_idx]))
# ```
#
# **5.3**
# ```python
# def zero_shot(E_docs, E_labels):
#     return (np.asarray(E_docs) @ np.asarray(E_labels).T).argmax(axis=1)
# ```
#
# **5.4 inside the loop** (drop self, keep k)
# ```python
# neighbours = [j for j in row if j != i][:k]
# counts[neighbours] += 1
# ```
