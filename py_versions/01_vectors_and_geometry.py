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
# # 01 · Vectors and geometry: build embeddings by hand
# **Time: about 60 minutes. Needs no model download and no GPU.**
#
# Goal: understand what an embedding *is* before any neural network appears. We build three kinds of vector by hand (hand-crafted, sparse TF-IDF, dense LSA), learn the similarity measures you will use all day, and see why high-dimensional space behaves strangely.
#
# By the end you should be able to answer, in your own words:
# 1. What does it mean for "geometry to encode meaning"?
# 2. Why is cosine similarity the default, and when do dot product and cosine disagree?
# 3. What is the difference between a sparse and a dense representation, and what problem does dense solve?
# 4. Why can a similarity of 0.3 mean "very related" in one model and "unrelated" in another?

# %%
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

np.set_printoptions(precision=3, suppress=True, linewidth=120)
rng = np.random.default_rng(0)

# %% [markdown]
# ## 1. An embedding is just a function from things to vectors
#
# Start with the most transparent embedding possible: we choose the dimensions ourselves.

# %%
# Each row is an item. Each column is a feature *we* decided on: [is_animal, is_edible, size (0 to 1), is_domestic]
features = ["animal", "edible", "size", "domestic"]
items = {
    "dog":    [1, 0, 0.4, 1],
    "cat":    [1, 0, 0.2, 1],
    "wolf":   [1, 0, 0.5, 0],
    "apple":  [0, 1, 0.1, 0],
    "bread":  [0, 1, 0.2, 0],
    "cow":    [1, 1, 0.9, 1],
}
names = list(items)
E_hand = np.array([items[n] for n in names], dtype=float)

sim = cosine_similarity(E_hand)
print("      " + "  ".join(f"{n:>5}" for n in names))
for n, row in zip(names, sim):
    print(f"{n:>5} " + "  ".join(f"{v:5.2f}" for v in row))

# %% [markdown]
# Dogs and cats are close, apples and bread are close, and the cow sits somewhere between the animals and the food. **That is the whole idea.** A learned embedding does the same thing, with two differences:
# - nobody chooses the dimensions; the model discovers them from data,
# - there are hundreds or thousands of them, and individual dimensions are usually **not** human-readable (the meaning is spread across many dimensions, a "distributed representation").
#
# So when someone asks "what does dimension 117 mean?", the honest answer is usually "nothing by itself". Directions in the space can carry meaning (you will see this with word analogies in notebook 05), but coordinates generally do not.

# %% [markdown]
# ## 2. Sparse vectors: bag-of-words and TF-IDF
#
# Before neural embeddings, the standard way to turn text into numbers was one dimension **per vocabulary word**.
#
# - **One-hot**: a single word is a vector with a 1 at its index. Every pair of different words has similarity 0, so "car" and "automobile" are as unrelated as "car" and "banana".
# - **Bag-of-words (BoW)**: a document is the sum of its one-hot vectors, i.e. word counts. Word order is discarded.
# - **TF-IDF**: re-weight counts so that words that appear in every document (like "the") count for little and rare, informative words count for more.
#
# $$\text{tfidf}(t, d) = \text{tf}(t, d) \times \text{idf}(t), \qquad \text{idf}(t) = \ln\frac{1 + n}{1 + \text{df}(t)} + 1$$
#
# where `n` is the number of documents and `df(t)` is the number of documents that contain term `t`. (This is scikit-learn's "smooth idf" variant; textbooks differ slightly. Always check which formula a library uses.) Finally each row is scaled to unit length (L2 norm).

# %%
docs = [
    "The chef simmered the tomato sauce with garlic and basil",
    "Add olive oil and chopped onions to the hot pan",
    "She baked fresh bread and a lemon cake for dinner",
    "The striker scored twice in the second half of the match",
    "The goalkeeper saved a penalty and the team won the league",
    "Fans filled the stadium to watch the football final",
    "The central bank raised interest rates to fight inflation",
    "Investors sold shares as the stock market fell sharply",
    "He bought an automobile after saving money for a year",
    "She drove her car to the supermarket to buy groceries",
]

vec = TfidfVectorizer()            # all defaults: lowercase, token pattern \b\w\w+\b, smooth idf, L2 norm
X = vec.fit_transform(docs)        # sparse matrix (n_docs x vocabulary)
print("shape:", X.shape, "| non-zero entries:", X.nnz, f"| density: {X.nnz / np.prod(X.shape):.1%}")
print("first 15 vocabulary terms:", vec.get_feature_names_out()[:15])

# %% [markdown]
# ### Exercise 1.1: implement TF-IDF yourself
# Complete `tfidf_by_hand` so that it reproduces scikit-learn's matrix exactly. Steps: tokenise, build a sorted vocabulary, count term frequencies, compute `idf` with the formula above, multiply, L2-normalise each row.

# %%
TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")      # scikit-learn's default tokeniser


def tfidf_by_hand(documents):
    tokenised = [TOKEN_RE.findall(d.lower()) for d in documents]
    vocab = sorted({w for toks in tokenised for w in toks})
    index = {w: i for i, w in enumerate(vocab)}
    n = len(documents)

    # 1. raw term counts: matrix (n_docs x vocab)
    tf = np.zeros((n, len(vocab)))
    ...  # fill tf

    # 2. document frequency per term and idf
    df = ...
    idf = ...

    # 3. weight and normalise
    W = ...
    ...
    return vocab, W


vocab_h, W_h = tfidf_by_hand(docs)

# %%
# Check cell
assert list(vocab_h) == list(vec.get_feature_names_out()), "vocabulary should match (sorted)"
assert np.allclose(W_h, X.toarray()), "weights should match scikit-learn exactly"
print("Your TF-IDF matches scikit-learn.")

# %% [markdown]
# ### What TF-IDF can and cannot do
# Look at the similarity between the two "car" sentences (documents 8 and 9). They are about the same thing but share no content words at all.

# %%
S = cosine_similarity(X)
print("sim(doc8 'automobile', doc9 'car') =", S[8, 9].round(3))
print("sim(doc3 'striker',    doc4 'goalkeeper') =", S[3, 4].round(3))
print("sim(doc3 'striker',    doc5 'football') =", S[3, 5].round(3))

# %% [markdown]
# Sentences that mean nearly the same thing but use different words score about zero. This is the **vocabulary mismatch problem**, the reason dense embeddings were invented. Hold on to that pair: "automobile" and "car" will come back in notebooks 03 and 04.
#
# Sparse methods still matter in 2026. They are excellent when exact terms matter (product codes, names, rare jargon) and they are the "BM25" half of the hybrid search you will build in notebook 06.

# %% [markdown]
# ### Parameters: `TfidfVectorizer`
#
# | Parameter | What it does | Typical choice | Watch out for |
# |---|---|---|---|
# | `lowercase` | fold case before tokenising | `True` | loses "US" vs "us" |
# | `stop_words` | drop very common words | `"english"` or `None` | stop-word lists are language specific; dropping them hurts phrase queries |
# | `ngram_range` | also use word pairs, triples | `(1, 1)` or `(1, 2)` | vocabulary size explodes with n |
# | `min_df` / `max_df` | ignore terms that are too rare / too common (count or fraction) | `min_df=2`, `max_df=0.8` | `min_df=1` keeps typos and one-off tokens |
# | `max_features` | keep only the most frequent terms | `None` or 50k | arbitrary cut-off |
# | `sublinear_tf` | use `1 + ln(tf)` instead of raw counts | `True` for long documents | none really; often helps |
# | `norm` | row normalisation | `"l2"` | without it, long documents dominate dot products |
# | `use_idf`, `smooth_idf` | enable idf; add 1 to document counts to avoid division by zero | both `True` | |
# | `token_pattern` | regex defining a token | default drops single characters | custom needed for code, emojis, non-Latin scripts |

# %% [markdown]
# ## 3. Similarity and distance
#
# Once things are vectors, "how similar?" becomes arithmetic. The four you will meet:
#
# | Measure | Formula | Range | Notes |
# |---|---|---|---|
# | **Dot product** | $a \cdot b = \sum_i a_i b_i$ | unbounded | grows with vector length; many models are trained with it |
# | **Cosine similarity** | $\dfrac{a \cdot b}{\lVert a\rVert\,\lVert b\rVert}$ | $[-1, 1]$ | only the *angle* matters, not the length |
# | **Euclidean distance** | $\lVert a - b\rVert_2$ | $[0, \infty)$ | lower is closer; sensitive to length |
# | **Manhattan distance** | $\sum_i \lvert a_i - b_i\rvert$ | $[0, \infty)$ | rarely used for text embeddings |
#
# **The key identity.** If both vectors have length 1, then
# $$\lVert a - b\rVert^2 = 2 - 2\,\cos(a, b), \qquad a \cdot b = \cos(a, b).$$
# So on L2-normalised vectors, dot product, cosine and Euclidean distance all give **the same ranking**. This is why most vector databases ask you to normalise once and then use the fastest operation (dot product).

# %%
a = rng.normal(size=64)
b = rng.normal(size=64)
a_u, b_u = a / np.linalg.norm(a), b / np.linalg.norm(b)

cos = float(a_u @ b_u)
print("cosine                      :", round(cos, 6))
print("dot of unit vectors         :", round(float(a_u @ b_u), 6))
print("squared euclid of unit vecs :", round(float(np.sum((a_u - b_u) ** 2)), 6))
print("2 - 2*cosine                :", round(2 - 2 * cos, 6))

# %% [markdown]
# ### Exercise 1.2: cosine similarity matrix
# Implement `cosine_matrix(A, B)` returning the matrix of cosines between every row of `A` and every row of `B`, using only numpy and no loops. Guard against zero-length vectors.

# %%
def cosine_matrix(A, B):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    ...


# %%
# Check cell
A, B = rng.normal(size=(5, 16)), rng.normal(size=(7, 16))
assert cosine_matrix(A, B).shape == (5, 7)
assert np.allclose(cosine_matrix(A, B), cosine_similarity(A, B))
assert np.allclose(cosine_matrix(A, A).diagonal(), 1.0)
assert np.isfinite(cosine_matrix(np.zeros((1, 16)), B)).all(), "zero vectors must not produce NaN"
print("cosine_matrix works.")

# %% [markdown]
# ### When do dot product and cosine disagree?
# Whenever vector *length* carries information. In count-based vectors, a long document has bigger counts. In some trained models, length can encode confidence or frequency.

# %%
short_doc = np.array([1.0, 1.0, 0.0])
long_doc = 10 * short_doc                     # same direction, ten times "louder"
query = np.array([1.0, 0.0, 0.0])
other = np.array([2.0, 0.1, 0.0])             # slightly different direction, different length

for name, d in [("short_doc", short_doc), ("long_doc", long_doc), ("other", other)]:
    print(f"{name:10s} dot={query @ d:6.2f}  cosine={cosine_matrix(query[None], d[None])[0, 0]:5.3f}")

# %% [markdown]
# `long_doc` beats `short_doc` on dot product purely because it is longer; cosine treats them as identical. **Rule of thumb:** use whatever the model was trained with. The model card tells you, and `SentenceTransformer.similarity_fn_name` stores it. If you are unsure and the vectors are normalised, it does not matter.

# %% [markdown]
# ## 4. Dense vectors from counts: Latent Semantic Analysis (LSA)
#
# The oldest trick for getting a *dense* vector from text: take the TF-IDF matrix $X$ (documents × words) and factorise it with a truncated singular value decomposition,
# $$X \approx U_k \Sigma_k V_k^\top .$$
# Each row of $U_k \Sigma_k$ is a $k$-dimensional dense embedding of a document; each row of $V_k$ is a $k$-dimensional embedding of a word. Words that co-occur in the same documents end up with similar vectors, even if they never appear *together* in one sentence. Intuitively, SVD keeps the $k$ directions that explain the most variance in the data and discards the noise.
#
# We need more than ten sentences for this to mean anything. Gensim ships a small real corpus (about 300 Australian news articles) that we can use offline.

# %%
from gensim.test.utils import datapath

with open(datapath("lee_background.cor"), encoding="utf-8", errors="ignore") as f:
    news = [line.strip() for line in f if line.strip()]
print(len(news), "documents. Example:\n", news[0][:300], "...")

# %%
tfidf = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.5, sublinear_tf=True)
X_news = tfidf.fit_transform(news)
print("TF-IDF matrix:", X_news.shape)

K = 50
svd = TruncatedSVD(n_components=K, random_state=0)
Z = svd.fit_transform(X_news)                           # document embeddings (n_docs x K)
print("dense embedding matrix:", Z.shape, "| variance kept:", svd.explained_variance_ratio_.sum().round(3))

# %%
Z_unit = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)   # normalise so dot == cosine


def show_neighbours(i, k=3):
    scores = Z_unit @ Z_unit[i]
    order = np.argsort(-scores)[1 : k + 1]
    print(f"QUERY  : {news[i][:140]}")
    for j in order:
        print(f"  {scores[j]:.2f} : {news[j][:140]}")
    print()


for i in (0, 10, 42):
    show_neighbours(i)

# %% [markdown]
# Documents about the same topic cluster together, using only counts and linear algebra. The same method gives **word** vectors:

# %%
terms = tfidf.get_feature_names_out()
term_index = {t: i for i, t in enumerate(terms)}
W_vec = svd.components_.T * svd.singular_values_            # (vocab x K)
W_unit = W_vec / np.maximum(np.linalg.norm(W_vec, axis=1, keepdims=True), 1e-12)


def nearest_words(word, k=8):
    if word not in term_index:
        print(f"'{word}' not in vocabulary")
        return
    scores = W_unit @ W_unit[term_index[word]]
    order = np.argsort(-scores)[1 : k + 1]
    print(f"{word:>12} -> " + ", ".join(terms[j] for j in order))


for w in ["israeli", "police", "bush", "firefighters", "market"]:
    nearest_words(w)

# %% [markdown]
# ### Parameters: LSA (`TruncatedSVD`)
#
# | Parameter | What it does | Typical | Effect of changing it |
# |---|---|---|---|
# | `n_components` ($k$) | embedding dimension | 100 to 300 for real corpora | too small: topics merge; too large: noise and slow, approaches the original sparse space |
# | `algorithm` | `"randomized"` (fast, default) or `"arpack"` (exact) | default | randomised is fine unless you need exact reproducibility |
# | `n_iter`, `random_state` | accuracy and reproducibility of the randomised solver | `random_state` fixed | results shift slightly between runs if you do not fix the seed |
#
# ### Exercise 1.3: how many dimensions do you need?
# For $k \in \{5, 10, 25, 50, 100, 200\}$ compute the LSA embeddings and measure how well the nearest-neighbour structure agrees with the full TF-IDF space: for 100 random documents, what fraction of the top-5 TF-IDF neighbours also appear in the top-5 LSA neighbours? Plot agreement against $k$.

# %%
def knn_overlap(P, Q, n_queries=100, k=5, seed=0):
    """Mean fraction of top-k neighbours of a query in space P that are also top-k in space Q."""
    ...


# %%
# Check cell (a sanity test on the function, then run the experiment yourself)
P = rng.normal(size=(60, 8))
assert abs(knn_overlap(P, P, n_queries=20, k=5) - 1.0) < 1e-9, "a space must agree perfectly with itself"
Q_random = rng.normal(size=(60, 8))
assert knn_overlap(P, Q_random, n_queries=20, k=5) < 0.5, "unrelated spaces should agree poorly"
print("knn_overlap behaves sensibly.")

# %%
ks = [5, 10, 25, 50, 100, 200]
overlaps = []
X_dense_full = X_news                                  # sparse TF-IDF: you may need .toarray() or sklearn's cosine_similarity
for k_ in ks:
    Zk = TruncatedSVD(n_components=k_, random_state=0).fit_transform(X_news)
    overlaps.append(...)                               # call knn_overlap(X_news.toarray(), Zk)
plt.plot(ks, overlaps, marker="o")
plt.xlabel("LSA dimension k")
plt.ylabel("top-5 neighbour overlap with TF-IDF")
plt.show()

# %% [markdown]
# ## 5. High-dimensional geometry (why intuition from 2D and 3D fails)
#
# Three facts every embedding practitioner should have seen with their own eyes.
#
# **Fact 1: random directions are nearly orthogonal.** For random vectors in $d$ dimensions, the cosine is centred on 0 with a standard deviation of about $1/\sqrt{d}$.
#
# **Fact 2: distances concentrate.** In high dimensions, the nearest and farthest random neighbours of a point are almost equally far away. "Nearest neighbour" becomes fragile for unstructured data.
#
# **Fact 3: real embeddings are not random.** They live near a much lower-dimensional structure, which is why nearest-neighbour search still works.

# %%
dims = [2, 8, 32, 128, 512, 2048]
print(f"{'d':>6} | {'std of random cosine':>20} | {'1/sqrt(d)':>9} | {'(max-min)/min distance':>22}")
for d in dims:
    V = rng.normal(size=(2000, d))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    cosines = V[:1000] @ V[1000:1010].T                 # 1000 x 10 random cosines
    dist = np.linalg.norm(V[1:] - V[0], axis=1)         # distances from one point to all others
    print(f"{d:6d} | {cosines.std():20.4f} | {1 / np.sqrt(d):9.4f} | {(dist.max() - dist.min()) / dist.min():22.3f}")

# %% [markdown]
# (The $d = 2$ row is huge because with so few dimensions the nearest point can sit almost on top of the query.) **Read the table.** At $d = 2048$ a random pair has cosine about $\pm 0.02$, and the relative gap between the nearest and farthest point has almost closed. In a trained model, unrelated sentences often still sit at cosines well above zero, because real embeddings do not fill the space evenly (you will measure this for a real model in notebook 05). How far above zero depends heavily on the model. That is why **absolute similarity values are not comparable across models**, and why picking a threshold requires data (notebook 07).

# %% [markdown]
# ## Summary
#
# - An embedding maps objects to vectors so that geometry reflects similarity. Learned dimensions are usually not individually interpretable.
# - Sparse vectors (TF-IDF, BM25) are exact-term matchers: strong, cheap, but blind to synonyms.
# - Dense vectors compress co-occurrence structure into a few hundred floats. LSA does it with linear algebra; neural models do it with training.
# - Normalise once, then dot product = cosine = Euclidean ranking.
# - Always ask: what trained this notion of similarity, and is that the one my task needs?
#
# ### In practice
# - Professionals still ship TF-IDF/BM25 as a baseline in every search project. If your dense model cannot beat it on your own queries, you do not have a model problem to solve yet; you have a data or evaluation problem.
# - Treat similarity scores as *ranks*, not probabilities. Calibrate any threshold on labelled data from your domain.
#
# **Next:** notebook 02 learns *word* vectors from raw text with a tiny neural network, without any SVD.

# %% [markdown]
# ## Solutions
# Open only after you have tried. Each snippet replaces the `...` in the exercise.
#
# **1.1 `tfidf_by_hand`**
# ```python
# for i, toks in enumerate(tokenised):
#     for w, c in Counter(toks).items():
#         tf[i, index[w]] = c
# df = (tf > 0).sum(axis=0)
# idf = np.log((1 + n) / (1 + df)) + 1
# W = tf * idf
# W = W / np.linalg.norm(W, axis=1, keepdims=True)
# ```
#
# **1.2 `cosine_matrix`**
# ```python
# An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
# Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
# return An @ Bn.T
# ```
#
# **1.3 `knn_overlap` and the loop**
# ```python
# def knn_overlap(P, Q, n_queries=100, k=5, seed=0):
#     r = np.random.default_rng(seed)
#     idx = r.choice(len(P), size=min(n_queries, len(P)), replace=False)
#     SP, SQ = cosine_similarity(P[idx], P), cosine_similarity(Q[idx], Q)
#     for row, i in enumerate(idx):          # exclude the query itself
#         SP[row, i] = SQ[row, i] = -np.inf
#     top_p = np.argsort(-SP, axis=1)[:, :k]
#     top_q = np.argsort(-SQ, axis=1)[:, :k]
#     return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(top_p, top_q)]))
#
# overlaps.append(knn_overlap(X_news.toarray(), Zk))
# ```
