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
# # 02 · Word2vec: learning embeddings from raw text
# **Time: about 75 minutes.** CPU only. The from-scratch part needs no download; the gensim experiments optionally download the `text8` corpus (about 30 MB zipped).
#
# In notebook 01 the embedding came from linear algebra on counts. Here a tiny neural network *learns* it by solving a prediction game. This is the first notebook where "training an embedding model" is literal, and every idea in it (contrastive objectives, negative sampling, dynamic context windows, subsampling) reappears inside modern sentence encoders.
#
# **You will:**
# 1. derive the skip-gram negative-sampling (SGNS) objective and its gradients,
# 2. implement and train it from scratch in NumPy,
# 3. reproduce it with gensim and learn every hyperparameter by changing it,
# 4. see what fastText's subword trick buys you, and where static embeddings stop working.

# %%
import os
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from gensim.test.utils import datapath
from gensim.utils import simple_preprocess

np.set_printoptions(precision=3, suppress=True, linewidth=120)

# %% [markdown]
# ## 1. The idea: you shall know a word by the company it keeps
#
# The **distributional hypothesis** (Harris 1954, Firth 1957): words that occur in similar contexts have similar meanings. Word2vec (Mikolov et al., 2013) turns this into a prediction task.
#
# **Skip-gram.** Slide a window over text. For each *centre* word $w_c$ and each *context* word $w_o$ within the window, train the model to predict the context from the centre.
#
# ```
# text:    the  quick  brown  [fox]  jumps  over  the  lazy  dog
# window=2:            ↑↑      centre   ↑↑
# pairs:   (fox, quick) (fox, brown) (fox, jumps) (fox, over)
# ```
#
# **Why that produces useful vectors.** To predict the same contexts, two words need similar vectors. "Dog" and "cat" appear near "pet", "fed", "vet", so the model pushes them together.
#
# **Two vectors per word.** The model keeps an *input* matrix $W_{in}$ (used when the word is the centre) and an *output* matrix $W_{out}$ (used when it is the context). After training you normally keep $W_{in}$ (gensim's `wv.vectors`).
#
# ### The objective, with negative sampling
# A full softmax over a 100,000-word vocabulary for every pair is far too expensive. **Negative sampling** replaces it with a cheap binary classification: is this pair a *real* (centre, context) pair, or a *fake* one made by pairing the centre with a random word?
#
# $$\mathcal{L} = -\log \sigma(u_o^\top v_c) \;-\; \sum_{k=1}^{K} \log \sigma(-u_{n_k}^\top v_c)$$
#
# where $v_c = W_{in}[c]$, $u_o = W_{out}[o]$, $n_k$ are $K$ negative words sampled from the noise distribution, and $\sigma(x) = 1/(1+e^{-x})$. The first term pulls the true pair together (high dot product); the second pushes random pairs apart.
#
# **Gradients** (let $g_o = \sigma(u_o^\top v_c) - 1$ and $g_k = \sigma(u_{n_k}^\top v_c)$):
# $$\frac{\partial \mathcal{L}}{\partial u_o} = g_o\, v_c,\qquad \frac{\partial \mathcal{L}}{\partial u_{n_k}} = g_k\, v_c,\qquad \frac{\partial \mathcal{L}}{\partial v_c} = g_o\, u_o + \sum_k g_k\, u_{n_k}.$$
#
# This is the same *shape* as the InfoNCE/contrastive loss in notebook 08: one positive, several negatives, similarity scores through a sigmoid or softmax.

# %% [markdown]
# ## 2. Data preparation, step by step
# Corpus: about 300 Australian news articles that ship with gensim (about 60,000 tokens). That is tiny, so quality will be modest, but it trains in seconds and lets you inspect every step.

# %%
with open(datapath("lee_background.cor"), encoding="utf-8", errors="ignore") as f:
    corpus = [simple_preprocess(line) for line in f if line.strip()]   # lowercase, strip punctuation, tokens of 2 to 15 chars
print(len(corpus), "documents,", sum(map(len, corpus)), "tokens")
print(corpus[0][:25])

# %% [markdown]
# ### 2.1 Vocabulary and `min_count`
# Words seen fewer than `min_count` times are dropped. Rare words get unreliable vectors (too few contexts to learn from) and bloat the matrices.

# %%
def build_vocab(sentences, min_count=5):
    counts = Counter(w for s in sentences for w in s)
    vocab = [w for w, c in counts.most_common() if c >= min_count]
    word2id = {w: i for i, w in enumerate(vocab)}
    freqs = np.array([counts[w] for w in vocab], dtype=np.float64)
    return vocab, word2id, freqs


vocab, word2id, freqs = build_vocab(corpus, min_count=5)
print("vocabulary size:", len(vocab), "| most common:", vocab[:10])

# %% [markdown]
# ### 2.2 Subsampling frequent words
# "the", "of", "to" co-occur with everything and teach the model little. Word2vec randomly **discards** frequent tokens before building pairs. Mikolov's paper gives the discard probability $1 - \sqrt{t/f(w)}$ where $f(w)$ is the word's corpus frequency and $t$ a threshold (typically $10^{-3}$ to $10^{-5}$). The reference C implementation (and gensim) use the equivalent *keep* probability
#
# $$P_{keep}(w) = \left(\sqrt{\tfrac{f(w)}{t}} + 1\right)\frac{t}{f(w)}, \quad \text{clipped to } [0, 1].$$
#
# ### Exercise 2.1: implement `keep_probability`
# Words with $f \le t$ must be kept always (probability 1).

# %%
def keep_probability(freqs, t=1e-3):
    f = freqs / freqs.sum()
    ...


# %%
# Check cell
_p = keep_probability(np.array([1.0, 10.0, 1000.0, 100000.0]), t=1e-3)
assert _p.shape == (4,) and np.all(_p <= 1.0) and np.all(_p > 0)
assert _p[0] == 1.0, "very rare words are always kept"
assert np.all(np.diff(_p) <= 1e-12), "more frequent -> less likely to be kept"
print("keep_probability OK:", _p)

# %% [markdown]
# ### 2.3 Generating training pairs with a *dynamic window*
# For each centre position the effective window is drawn uniformly from $1..\text{window}$, so nearer words are used more often than distant ones. Gensim does this by default (`shrink_windows=True`).

# %%
def make_pairs(sentences, word2id, p_keep, window=5, rng=None):
    rng = rng or np.random.default_rng(0)
    centres, contexts = [], []
    for s in sentences:
        ids = [word2id[w] for w in s if w in word2id]                      # out-of-vocabulary tokens vanish
        ids = [i for i in ids if rng.random() < p_keep[i]]                 # subsample frequent words
        for pos, c in enumerate(ids):
            b = int(rng.integers(1, window + 1))                           # dynamic window radius
            for q in range(max(0, pos - b), min(len(ids), pos + b + 1)):
                if q != pos:
                    centres.append(c)
                    contexts.append(ids[q])
    return np.array(centres), np.array(contexts)


# %% [markdown]
# ### 2.4 The noise distribution for negatives
# Negatives are not drawn uniformly. Word2vec samples from the unigram distribution raised to the power 0.75, which boosts rare words relative to their frequency but keeps frequent ones likelier than average:
# $$P_{noise}(w) \propto f(w)^{0.75}.$$
# Gensim exposes the exponent as `ns_exponent`.

# %%
def noise_distribution(freqs, power=0.75):
    p = freqs ** power
    return p / p.sum()


# %% [markdown]
# ## 3. The model and its gradients
# ### Exercise 2.2: implement the gradients
# The loss function is given. Implement `sgns_grads` using the formulas above, then verify it against numerical differentiation. A gradient bug is the classic way to waste a day, so we test before we train.

# %%
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def sgns_loss(W_in, W_out, c, o, neg):
    """Mean SGNS loss over a batch. c, o: (B,) ids. neg: (B, K) ids."""
    v = W_in[c]                                   # (B, d)
    u_pos = W_out[o]                              # (B, d)
    u_neg = W_out[neg]                            # (B, K, d)
    s_pos = np.sum(v * u_pos, axis=1)             # (B,)
    s_neg = np.einsum("bd,bkd->bk", v, u_neg)     # (B, K)
    loss = -np.log(sigmoid(s_pos) + 1e-10) - np.sum(np.log(sigmoid(-s_neg) + 1e-10), axis=1)
    return loss.mean()


def sgns_grads(W_in, W_out, c, o, neg):
    """Gradients of the SUM of per-pair losses w.r.t. the rows used.

    Returns (dv, du_pos, du_neg) with shapes (B, d), (B, d), (B, K, d).
    """
    v, u_pos, u_neg = W_in[c], W_out[o], W_out[neg]
    s_pos = np.sum(v * u_pos, axis=1)
    s_neg = np.einsum("bd,bkd->bk", v, u_neg)
    g_pos = ...                                   # sigma(s_pos) - 1                    shape (B,)
    g_neg = ...                                   # sigma(s_neg)                        shape (B, K)
    dv = ...                                      # g_pos * u_pos + sum_k g_neg * u_neg
    du_pos = ...                                  # g_pos * v
    du_neg = ...                                  # g_neg * v (broadcast over K)
    return dv, du_pos, du_neg


# %%
# Check cell: compare with finite differences on a tiny random problem.
_r = np.random.default_rng(1)
V_, d_, B_, K_ = 12, 5, 3, 4
_Wi, _Wo = _r.normal(size=(V_, d_)), _r.normal(size=(V_, d_))
_c, _o, _n = _r.integers(0, V_, B_), _r.integers(0, V_, B_), _r.integers(0, V_, (B_, K_))
dv, dup, dun = sgns_grads(_Wi, _Wo, _c, _o, _n)

# numerical gradient for the first centre row (accounting for repeated ids by summing)
_eps, _num = 1e-6, np.zeros(d_)
for j in range(d_):
    plus, minus = _Wi.copy(), _Wi.copy()
    plus[_c[0], j] += _eps
    minus[_c[0], j] -= _eps
    _num[j] = (sgns_loss(plus, _Wo, _c, _o, _n) - sgns_loss(minus, _Wo, _c, _o, _n)) * B_ / (2 * _eps)   # loss is a mean, grads are for the sum
analytic = dv[_c == _c[0]].sum(axis=0)
assert np.allclose(analytic, _num, atol=1e-5), (analytic, _num)
print("Gradients match numerical differentiation.")

# %% [markdown]
# ### Training loop
# Plain minibatch SGD with a linearly decaying learning rate (as in the original). Updates use `np.add.at` so that a word appearing twice in a batch receives both updates.

# %%
def train_sgns(sentences, dim=50, window=5, negatives=5, min_count=5, sample=1e-3, epochs=15,
               lr0=0.025, lr_min=0.0001, batch_size=64, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    vocab, word2id, freqs = build_vocab(sentences, min_count)
    V = len(vocab)
    p_keep = keep_probability(freqs, sample)
    noise_cdf = np.cumsum(noise_distribution(freqs))
    W_in = rng.uniform(-0.5 / dim, 0.5 / dim, size=(V, dim))         # tiny random init (as in the C code)
    W_out = np.zeros((V, dim))                                       # output vectors start at zero
    history, total_steps, step = [], None, 0

    for epoch in range(epochs):
        c_all, o_all = make_pairs(sentences, word2id, p_keep, window, rng)   # fresh subsampling each epoch
        perm = rng.permutation(len(c_all))
        c_all, o_all = c_all[perm], o_all[perm]
        n_batches = int(np.ceil(len(c_all) / batch_size))
        if total_steps is None:
            total_steps = n_batches * epochs
        epoch_loss = 0.0
        for b in range(n_batches):
            c = c_all[b * batch_size:(b + 1) * batch_size]
            o = o_all[b * batch_size:(b + 1) * batch_size]
            neg = np.searchsorted(noise_cdf, rng.random((len(c), negatives)))   # sample from noise dist.
            neg = np.minimum(neg, V - 1)
            lr = max(lr_min, lr0 * (1 - step / total_steps))
            epoch_loss += sgns_loss(W_in, W_out, c, o, neg) * len(c)
            dv, du_pos, du_neg = sgns_grads(W_in, W_out, c, o, neg)
            np.add.at(W_in, c, -lr * dv)
            np.add.at(W_out, o, -lr * du_pos)
            np.add.at(W_out, neg.ravel(), -lr * du_neg.reshape(-1, dim))
            step += 1
        history.append(epoch_loss / len(c_all))
        if verbose and (epoch % 3 == 0 or epoch == epochs - 1):
            print(f"epoch {epoch + 1:2d}/{epochs}  pairs={len(c_all):7d}  mean loss={history[-1]:.4f}")
    return vocab, word2id, W_in, W_out, history


# %%
# ~10 to 40 seconds on a laptop CPU
t0 = time.time()
vocab_s, word2id_s, W_in, W_out, history = train_sgns(corpus, dim=50, epochs=15)
print(f"trained in {time.time() - t0:.1f}s")
plt.plot(history, marker="o")
plt.xlabel("epoch")
plt.ylabel("mean SGNS loss")
plt.title("Loss should fall steadily")
plt.show()

# %%
def neighbours(word, W, word2id, vocab, k=8):
    if word not in word2id:
        print(f"'{word}' not in vocabulary")
        return
    Wn = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
    scores = Wn @ Wn[word2id[word]]
    best = np.argsort(-scores)[1 : k + 1]
    print(f"{word:>10} -> " + ", ".join(f"{vocab[j]} ({scores[j]:.2f})" for j in best))


for w in ["israeli", "police", "bush", "market", "fire"]:
    neighbours(w, W_in, word2id_s, vocab_s)

# %% [markdown]
# With only 60k tokens the neighbours are noisy, but you should see topical structure emerging from nothing but a prediction game. The same code scales to billions of tokens; only the data volume and speed engineering change.
#
# ### Exercise 2.3: what does the loss tell you?
# Train two more models, one with `negatives=1` and one with `negatives=15`. The final loss values are **not comparable** between them. Why not? (Hint: look at how many terms the loss sums.) Write one sentence, then compare neighbour quality on three words you choose.

# %%
# Your experiment here
...

# %% [markdown]
# ## 4. The same thing with gensim (fast, multi-threaded, production-grade)
#
# `gensim.models.Word2Vec` implements the same algorithm in optimised C. Here are all the parameters worth knowing.
#
# | Parameter | Default | What it does | How to think about it |
# |---|---|---|---|
# | `vector_size` | 100 | embedding dimension | 100 to 300 typical for static vectors. More dimensions help with more data; with little data they overfit. |
# | `window` | 5 | max distance between centre and context | **Small (2 to 3): syntactic/functional similarity** (words that substitute for each other). **Large (8 to 15): topical similarity** (words that appear in the same discussions). |
# | `min_count` | 5 | ignore words rarer than this | raise for huge corpora, lower for small ones. Rare words get poor vectors regardless. |
# | `sg` | 0 | 1 = skip-gram, 0 = CBOW | skip-gram is slower but better for rare words and small data; CBOW is faster and good for frequent words. |
# | `negative` | 5 | negatives per positive pair (0 disables) | 5 to 20 for small corpora, 2 to 5 for large ones. |
# | `ns_exponent` | 0.75 | shape of the noise distribution | 1.0 = raw frequency, 0 = uniform. Work on recommendation (Caselles-Dupré et al., 2018) found this exponent matters a lot for item sequences, so tune it there. |
# | `hs` | 0 | hierarchical softmax instead of negative sampling | rarely needed; helps for infrequent words. |
# | `sample` | 1e-3 | subsampling threshold $t$ | 1e-3 to 1e-5; smaller discards more frequent words. |
# | `alpha`, `min_alpha` | 0.025, 1e-4 | initial and final learning rate (linear decay) | lower for CBOW with big batches, rarely tuned. |
# | `epochs` | 5 | passes over the corpus | small corpora need 10 to 50; big ones 3 to 5. |
# | `cbow_mean` | 1 | CBOW: average (1) or sum (0) the context vectors | |
# | `shrink_windows` | True | dynamic window as in section 2.3 | keep on. |
# | `max_final_vocab` | None | cap vocabulary size | memory control. |
# | `workers` | 3 | threads | set to your CPU core count. |
# | `seed` | 1 | RNG seed | for exact reproducibility also use `workers=1` (threads make runs non-deterministic). |
#
# **Data for the experiments.** Small-corpus results are noisy, so for the experiments below we use `text8` (the first 100 MB of cleaned English Wikipedia). It downloads once (~30 MB). If you are offline, set `USE_TEXT8 = False` and the cells will fall back to the small news corpus.

# %%
from gensim.models import FastText, Word2Vec

USE_TEXT8 = True
TEXT8_SENTENCES = 3000      # each "sentence" is 1000 tokens; 3000 -> 3M tokens (fast). Use 17000 for the full corpus (~17M tokens).

if USE_TEXT8:
    import itertools

    import gensim.downloader as api

    text8 = api.load("text8")                                       # iterable of lists of tokens
    train_sents = list(itertools.islice(text8, TEXT8_SENTENCES))
else:
    train_sents = corpus
print("training sentences:", len(train_sents), "| tokens:", sum(map(len, train_sents)))
WORKERS = max(1, (os.cpu_count() or 2) - 1)


# %%
def evaluate(wv):
    """Two classic intrinsic tests, both shipped with gensim.

    analogies : 'a is to b as c is to ?' (e.g. paris:france :: rome:italy). Reports accuracy over questions whose words are in the vocabulary.
    wordsim353: correlation between model cosines and human similarity ratings (Spearman).
    """
    out = {}
    try:
        acc, _ = wv.evaluate_word_analogies(datapath("questions-words.txt"))
        out["analogy_acc"] = round(float(acc), 3)
    except Exception:
        out["analogy_acc"] = float("nan")
    try:
        _, (spearman, _), oov = wv.evaluate_word_pairs(datapath("wordsim353.tsv"))
        out["wordsim_spearman"] = round(float(spearman), 3)
        out["wordsim_oov_%"] = round(float(oov), 1)
    except Exception:
        out["wordsim_spearman"] = float("nan")
    return out


t0 = time.time()
base = Word2Vec(train_sents, vector_size=100, window=5, min_count=5, sg=1, negative=5, epochs=5, workers=WORKERS, seed=1)
print(f"trained in {time.time() - t0:.1f}s | vocabulary {len(base.wv)} words")
print(evaluate(base.wv))
for w in ["king", "paris", "computer", "israeli"]:
    if w in base.wv:
        print(f"{w:>10} ->", [x for x, _ in base.wv.most_similar(w, topn=6)])

# %% [markdown]
# ### Experiment: change one thing at a time
# Run the grid below. It trains one model per setting and tabulates the two intrinsic scores. **Before you run it, write your predictions** in the cell after the table. Prediction first, then evidence, is how you build intuition instead of trivia.

# %%
configs = {
    "baseline sg=1 w=5 d=100": dict(),
    "CBOW (sg=0)":             dict(sg=0),
    "window=2":                dict(window=2),
    "window=12":               dict(window=12),
    "dim=25":                  dict(vector_size=25),
    "dim=300":                 dict(vector_size=300),
    "negative=15":             dict(negative=15),
    "sample=1e-5":             dict(sample=1e-5),
    "epochs=1":                dict(epochs=1),
}
rows = []
for name, override in configs.items():
    kw = dict(vector_size=100, window=5, min_count=5, sg=1, negative=5, epochs=5, workers=WORKERS, seed=1)
    kw.update(override)
    t0 = time.time()
    m = Word2Vec(train_sents, **kw)
    rows.append({"setting": name, "seconds": round(time.time() - t0, 1), **evaluate(m.wv)})

import pandas as pd

results = pd.DataFrame(rows).set_index("setting")
results

# %%
# YOUR PREDICTIONS (write them BEFORE reading the table above):
# - window=2 vs window=12 on analogies / wordsim:
# - CBOW vs skip-gram:
# - dim=25 vs dim=300:
# - epochs=1:
# Then in one or two sentences, note what surprised you.
...

# %% [markdown]
# *(If you used the offline fallback corpus, most test words are out of vocabulary and the scores above are noise. Only trust the table when `wordsim_oov_%` is low.)*
#
# **How to read the results.** Intrinsic tests have real limits: they measure only English word similarity and analogy, they are noisy on small corpora, and a model that scores well on analogies may be worse for *your* downstream task. Professionals use them as quick sanity checks, then judge embeddings on the actual task (notebook 07).
#
# The classic pattern, for what it is worth: a **small window** tends to favour syntactic/analogy-style regularities (plural, tense), while a **large window** tends to favour topical relatedness (which WordSim-style tests reward). More epochs and more data usually help more than larger dimensions. Check whether your table shows that.

# %% [markdown]
# ## 5. Beyond word types: fastText and subwords
# Word2vec has one vector per *word type* and nothing for words it never saw. **fastText** (Bojanowski et al., 2017) represents a word as the sum of its character n-gram vectors (e.g. `<un`, `unh`, `nha`, ... for "unhappy"), so it can produce a vector for **any** string, including typos and rare morphological forms.
#
# Extra parameters: `min_n`/`max_n` (n-gram lengths, default 3 and 6) and `bucket` (number of hash buckets for n-grams, default 2,000,000; lower it to save memory).

# %%
t0 = time.time()
ft = FastText(corpus, vector_size=50, window=5, min_count=3, sg=1, epochs=15, min_n=3, max_n=6, workers=WORKERS, seed=1)
print(f"fastText trained in {time.time() - t0:.1f}s")
w2v_small = Word2Vec(corpus, vector_size=50, window=5, min_count=3, sg=1, epochs=15, workers=WORKERS, seed=1)

typo = "isreali"                  # misspelling of 'israeli'
print("in word2vec vocab?", typo in w2v_small.wv.key_to_index, "| in fastText vocab?", typo in ft.wv.key_to_index)
try:
    w2v_small.wv[typo]
except KeyError as e:
    print("word2vec fails:", str(e)[:70])
# fastText builds a vector for the unseen string from its character n-grams. Is it close to the right word?
print("fastText cosine(typo, 'israeli')  :", round(float(ft.wv.similarity("israeli", typo)), 3))
print("fastText cosine('market', 'israeli'):", round(float(ft.wv.similarity("israeli", "market")), 3), "(unrelated word, for scale)")

# %% [markdown]
# ## 6. Why this is not the end of the story
#
# Static embeddings are fast, tiny and surprisingly strong baselines, and they are still used in production for cheap features, keyword expansion and large-scale clustering. Their limits drive everything in notebook 03:
#
# 1. **One vector per word type.** "bank" has a single vector averaged over its river and money senses.
# 2. **No composition.** To embed a sentence you average word vectors, which throws away order and negation ("good" and "not good" become nearly identical).
# 3. **Closed vocabulary** (except fastText).
# 4. **Co-occurrence is not understanding**, so biases in the corpus become geometry (you will probe this in notebook 05).
#
# ### A theoretical bridge to notebook 01
# Levy and Goldberg (2014) showed that skip-gram with negative sampling implicitly factorises a word-context matrix of **shifted pointwise mutual information (PMI)**. That is the same family as LSA: factorise a co-occurrence matrix. SGNS does it with SGD and a clever weighting, which is what lets it stream over billions of tokens without ever building the matrix.
#
# ### In practice
# - For a quick, strong, cheap text baseline: average fastText or GloVe vectors, weight by TF-IDF, train a linear model. Beat that before spending GPU hours.
# - If you train word2vec on **non-text sequences** (shopping baskets, song playlists, click streams: "item2vec" / "prod2vec"), the "words" are items and the "sentences" are sessions. This is a standard recommender-system embedding technique, and it is where the `ns_exponent` and `window` choices differ most from the text defaults.
# - Always keep the *training corpus and preprocessing* with the model. A vector file alone is not reproducible.

# %% [markdown]
# ## Summary
# - Skip-gram turns "predict the neighbours" into a binary classification with negative sampling; the embeddings are a by-product.
# - Window size trades syntax for topic; subsampling and the 0.75 noise exponent are small tricks with large effects.
# - Gradient-check before you train, and predict before you measure.
# - Static embeddings cannot disambiguate or compose; contextual encoders can.
#
# **Next:** notebook 03 builds a sentence embedding from a transformer, stage by stage.

# %% [markdown]
# ## Solutions
#
# **2.1 `keep_probability`**
# ```python
# def keep_probability(freqs, t=1e-3):
#     f = freqs / freqs.sum()
#     p = (np.sqrt(f / t) + 1) * (t / f)
#     return np.minimum(p, 1.0)
# ```
#
# **2.2 gradients**
# ```python
# g_pos = sigmoid(s_pos) - 1
# g_neg = sigmoid(s_neg)
# dv = g_pos[:, None] * u_pos + np.einsum("bk,bkd->bd", g_neg, u_neg)
# du_pos = g_pos[:, None] * v
# du_neg = g_neg[:, :, None] * v[:, None, :]
# ```
#
# **2.3 discussion.** The loss is a sum of one positive term and $K$ negative terms, so its scale depends on $K$; with more negatives, each epoch's number is a sum over more terms and the baseline loss of an untrained model is higher. Compare models by downstream quality (neighbours, analogies, your task), never by raw training loss across different settings.
#
# ```python
# for k in (1, 15):
#     _, w2i, Wk, _, hist = train_sgns(corpus, negatives=k, epochs=15, verbose=False)
#     print(k, "final loss", round(hist[-1], 3))
#     for w in ("israeli", "police", "market"):
#         neighbours(w, Wk, w2i, list(w2i))
# ```
