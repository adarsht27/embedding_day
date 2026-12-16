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
# # 04 · Pretrained embedding models in practice
# **Time: about 60 minutes.** Downloads several models (the largest optional one is about 1.2 GB). The heavy cells are marked; each result is cached to `cache/`.
#
# Notebook 03 showed what a model *is*. This one is about **working with existing embeddings**: choosing a model, using its prompts correctly, shrinking vectors (truncation and quantisation), going multilingual, and calling a hosted API.
#
# **Contents**
# 1. How to choose: the model-card checklist and a verified shortlist
# 2. `encode()` parameters, all of them
# 3. Prompts and asymmetric retrieval
# 4. Multilingual models (English vs German test)
# 5. Matryoshka: shorter vectors on purpose
# 6. Quantisation: int8 and binary, with rescoring
# 7. Hosted APIs
# 8. A decision procedure you can reuse

# %%
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from emb_utils import (embed_cached, evaluate_rankings, get_device, l2_normalize, load_scifact,
                       make_subset, set_seed, topk_cosine)

set_seed(42)
DEVICE = get_device()
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print("device:", DEVICE)

# %% [markdown]
# ## 1. How to choose a model
#
# Before any benchmark, read the **model card** and answer these questions. A model that fails one of them is usually the wrong choice regardless of its leaderboard score.
#
# | Question | Why it matters |
# |---|---|
# | Which **languages** does it cover? | An English-only model degrades badly on other languages and on mixed text. |
# | What is the **maximum input length**, and what do your chunks look like? | Longer inputs are truncated silently (notebook 03). |
# | What **dimension** and **size** (parameters)? | Storage is `N × dim × bytes`; latency scales with parameters. |
# | Does it need **prompts or instructions** for queries vs documents? | Forgetting them silently lowers quality. |
# | What **similarity function** and **pooling** does it expect? | Cosine vs dot product; handled by `SentenceTransformer`, but not by every vector database default. |
# | **Licence** and access (gated? commercial use?) | Some weights need an accepted licence and a Hugging Face login. |
# | **Domain and recency** of training data | A model trained mostly on web text may not know your jargon. |
# | Does it support **Matryoshka** truncation, and quantisation? | Lets you trade accuracy for cost later without retraining. |
#
# ### A shortlist (facts taken from the model cards in December 2026)
#
# | Model | Size | Dim | Max tokens | Notes |
# |---|---|---|---|---|
# | `sentence-transformers/all-MiniLM-L6-v2` | 22.7M | 384 | 256 | Apache-2.0. Trained on over 1B sentence pairs. A fast, small baseline; English. |
# | `BAAI/bge-small-en-v1.5` | 33.4M | 384 | 512 | MIT. For retrieval, add the query instruction `Represent this sentence for searching relevant passages: ` to short queries, not to passages. |
# | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | ~0.1B | 384 | 128 | Apache-2.0. 50 languages. Small multilingual baseline, short inputs. |
# | `BAAI/bge-m3` | (not stated on card) | 1024 | 8192 | MIT. 100+ languages. Supports dense, sparse and multi-vector retrieval. No query instruction needed. |
# | `google/embeddinggemma-300m` | ~300M | 768 | 2048 | Gemma licence, gated (accept terms and log in). Matryoshka dims 512, 256, 128. Query/document prompt formats are defined. Do not use float16 (use float32 or bfloat16). |
# | `Qwen/Qwen3-Embedding-0.6B` | 0.6B | 1024 (user-defined 32 to 1024) | 32K | Apache-2.0. Instruction-aware: queries get a task instruction, documents get none. Matryoshka-style flexible output size. Larger 4B and 8B siblings exist. |
# | OpenAI `text-embedding-3-small` / `-large` (API) | n/a | 1536 / 3072 | 8192 | Hosted. A `dimensions` parameter shortens vectors. |
#
# New models appear monthly. In late 2026 third-party leaderboard summaries put Microsoft's MIT-licensed `harrier-oss-v1` family and the larger Qwen3-Embedding models near the top of the multilingual MTEB ranking, but **check the live leaderboard yourself** (link in `REFERENCES.md`) rather than trusting any static table, including this one.
#
# ### Reading the MTEB leaderboard critically
# - MTEB averages *many task types* (retrieval, classification, clustering, STS, reranking...). If you build search, look at the **retrieval** columns, not the overall mean.
# - Look at the **language/benchmark tab** that matches your data (English, multilingual, code, domain-specific).
# - Check the **zero-shot** indicator: a model trained on some benchmark datasets will score better on them than on your data.
# - Size and context length are columns for a reason. A 7B model that is 2 points better may cost 100 times more to serve.
# - Public benchmarks are a *filter* for choosing 2 to 3 candidates. The decision belongs to **your own evaluation** (notebook 07).

# %% [markdown]
# ### Exercise 4.1: a model-card checklist from code
# Many questions above can be answered by inspecting a loaded model. Write `describe_model(model)` that returns a dict with: embedding `dim`, `max_seq_length`, `similarity` (the model's similarity function name), `prompts` (names of defined prompts, possibly empty), and `modules` (list of class names in the pipeline, e.g. `["Transformer", "Pooling", "Normalize"]`).

# %%
def describe_model(model):
    return {
        "dim": ...,
        "max_seq_length": ...,
        "similarity": ...,
        "prompts": ...,
        "modules": ...,
    }


# %%
# Check cell
mini = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEVICE)
info = describe_model(mini)
print(info)
assert info["dim"] == 384 and info["max_seq_length"] == 256
assert info["modules"][0] == "Transformer" and "Pooling" in info["modules"]
print("describe_model works.")

# %% [markdown]
# ## 2. `encode()` and friends: every parameter
#
# Signature as of sentence-transformers 6.x (read from the installed library): `encode(inputs, prompt_name=None, prompt=None, batch_size=32, show_progress_bar=None, output_value='sentence_embedding', precision='float32', convert_to_numpy=True, convert_to_tensor=False, device=None, normalize_embeddings=False, truncate_dim=None, pool=None, chunk_size=None)`.
#
# | Parameter | What it does | Typical use / gotcha |
# |---|---|---|
# | `inputs` | a string or a list of strings | pass **lists**; one call per text is dramatically slower |
# | `prompt_name` | key into `model.prompts` (e.g. `"query"`) | preferred way to add a model's own query/document prompt |
# | `prompt` | a literal string prepended to every input | use when the model card gives an instruction but defines no named prompt |
# | `batch_size` | texts per forward pass | larger = faster until memory runs out; texts are sorted by length internally |
# | `show_progress_bar` | progress display | turn on for long jobs |
# | `output_value` | `"sentence_embedding"` or `"token_embeddings"` (per-token vectors) | token embeddings are for late-interaction (ColBERT-style) work |
# | `precision` | `float32`, `int8`, `uint8`, `binary`, `ubinary` | quantised output, section 6 |
# | `convert_to_numpy` / `convert_to_tensor` | return type | numpy for storage and FAISS; tensors for GPU math |
# | `device` | override device for this call | can also pass a list of devices for multi-process encoding |
# | `normalize_embeddings` | L2-normalise the output | needed if the model has no `Normalize` module and you use dot product |
# | `truncate_dim` | keep only the first N dimensions | only sensible for Matryoshka-trained models, section 5; **you still need to re-normalise** |
#
# Related helpers: `encode_query(...)` and `encode_document(...)` apply the model's own `"query"` and `"document"` prompts automatically and are the recommended entry points for retrieval; `model.similarity(a, b)` uses the model's similarity function; `model.similarity_fn_name` tells you which.
#
# And at load time, `SentenceTransformer(name, device=..., prompts=..., truncate_dim=..., trust_remote_code=..., revision=..., model_kwargs=..., processor_kwargs=..., backend="torch"|"onnx"|"openvino")`. Two matter most for reproducibility: **`revision`** (pin a commit hash) and **`trust_remote_code`** (only enable for repositories you trust: it executes code from the model repo).

# %% [markdown]
# ## 3. Prompts and asymmetric retrieval
#
# Some models treat the two sides of retrieval differently. A *query* ("what causes inflation?") and a *passage* (a paragraph of an article) are different kinds of text, and the model is trained to put each in the right place. You select the right treatment with **prompts**:
#
# - BGE-small: add a fixed instruction **only to queries**.
# - E5 family: prefix `query: ` / `passage: `.
# - Qwen3-Embedding: a task sentence for queries (`Instruct: {task}\nQuery:{query}`), nothing for documents.
# - EmbeddingGemma: `task: search result | query: ...` for queries and `title: none | text: ...` for documents.
#
# We test the effect on a small, hand-made retrieval problem with `bge-small-en-v1.5`.

# %%
bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device=DEVICE)
BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "

passages = [
    "Inflation rises when the supply of money grows faster than the output of goods and services.",
    "The mitochondria produce most of the chemical energy a cell needs to function.",
    "To reset your router, hold the small recessed button for ten seconds until the lights blink.",
    "The Treaty of Westphalia in 1648 ended the Thirty Years' War in Europe.",
    "Photosynthesis converts sunlight, water and carbon dioxide into glucose and oxygen.",
    "Central banks raise interest rates to cool down rapidly rising prices.",
]
queries_demo = ["why do prices go up over time?", "how do plants make food?", "my wifi box is not working", "when did the war end in 1648?"]
gold = [0, 4, 2, 3]       # index of the best passage for each query (query 0 also relates to passage 5)

P = bge.encode(passages, normalize_embeddings=True)
for label, prompt in [("no instruction", None), ("with instruction", BGE_QUERY_PROMPT)]:
    Q = bge.encode(queries_demo, prompt=prompt, normalize_embeddings=True)
    S = Q @ P.T
    ranks = [(np.argsort(-S[i]) == gold[i]).nonzero()[0][0] + 1 for i in range(len(queries_demo))]
    print(f"{label:17s} gold-passage rank per query: {ranks} | mean top1 margin: {np.mean([np.sort(S[i])[-1] - np.sort(S[i])[-2] for i in range(len(S))]):.3f}")

# %% [markdown]
# With four easy queries both settings probably get everything right; the point is the *mechanism*. The instruction changes scores, and on a real corpus it can change rankings. You cannot see this from four examples, which is why notebook 07 exists. (The BGE card says the instruction is for short queries in retrieval tasks, so it is part of the retrieval contract of this model.)
#
# ### Prompts as a configured part of the model
# Models that define prompts store them in `model.prompts`. Then retrieval code stays clean:

# %%
custom = SentenceTransformer("BAAI/bge-small-en-v1.5", device=DEVICE, prompts={"query": BGE_QUERY_PROMPT, "document": ""}, default_prompt_name=None)
print("prompts defined:", custom.prompts)
q_a = custom.encode_query(["how do plants make food?"], normalize_embeddings=True)
q_b = bge.encode(["how do plants make food?"], prompt=BGE_QUERY_PROMPT, normalize_embeddings=True)
print("encode_query == manual prompt:", np.allclose(q_a, q_b, atol=1e-5))

# %% [markdown]
# ### In practice
# - Put the prompt strings in **configuration next to the model name**, never hard-coded at call sites. Index time and query time must agree.
# - If a model needs no prompt, `encode_query`/`encode_document` simply behave like `encode`, so write retrieval code with those two methods and you can swap models without edits.

# %% [markdown]
# ## 4. Multilingual embeddings
# An embedding model is multilingual if sentences with the same meaning in different languages land close together. Test it directly with translation pairs: for each English sentence, its German translation should be the nearest German sentence.
#
# Compare an English-centric model with a multilingual one.

# %%
en = ["The weather is nice today.", "I would like to book a table for two.", "The central bank raised interest rates.",
      "Where is the nearest train station?", "She has been learning Spanish for three years.", "The meeting was postponed until Friday."]
de = ["Das Wetter ist heute schön.", "Ich möchte einen Tisch für zwei reservieren.", "Die Zentralbank hat die Zinsen erhöht.",
      "Wo ist der nächste Bahnhof?", "Sie lernt seit drei Jahren Spanisch.", "Das Treffen wurde auf Freitag verschoben."]


def translation_retrieval(model_name):
    m = SentenceTransformer(model_name, device=DEVICE)
    E, D = m.encode(en, normalize_embeddings=True), m.encode(de, normalize_embeddings=True)
    S = E @ D.T
    top1 = (S.argmax(axis=1) == np.arange(len(en))).mean()
    return top1, np.diag(S).mean(), (S.sum() - np.trace(S)) / (S.size - len(en))


for name in ["sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"]:
    top1, same, other = translation_retrieval(name)
    print(f"{name.split('/')[-1]:42s} translation top-1 = {top1:.0%} | mean cos(translation) = {same:.2f} | mean cos(other pairs) = {other:.2f}")

# %% [markdown]
# Look at both the **top-1 rate** and the **gap** between translation similarity and other-pair similarity. A good cross-lingual model has a clear gap. Also note this multilingual model reads at most 128 tokens: language coverage and length limits trade off, which is why the 8192-token multilingual `bge-m3` exists. If your corpus is German or mixed, put a multilingual model in the shortlist from the start.
#
# ### Exercise 4.2: your own language test
# Write 8 sentence pairs from *your* real use (for example technical German vs English, or abbreviations you use at work), run `translation_retrieval`-style evaluation, and note where the models fail. Small domain-specific probes like this find problems that leaderboards never will.

# %%
my_pairs_en = [...]
my_pairs_de = [...]

# %% [markdown]
# ## 5. Matryoshka embeddings: shorter vectors on purpose
#
# Normal embedding models spread information across **all** dimensions; cutting off the last half destroys the vector. **Matryoshka Representation Learning** (Kusupati et al., 2022) trains the model so that the *first* 32, 64, 128, ... dimensions are themselves good embeddings. Then you can choose the size at deployment time:
#
# | Dimension | Storage per vector (float32) | 1M vectors |
# |---|---|---|
# | 1024 | 4 KB | 4 GB |
# | 256 | 1 KB | 1 GB |
# | 64 | 256 B | 256 MB |
#
# **The rule: truncate, then re-normalise.** Slicing removes length information, so unit vectors are no longer unit length. Models like Qwen3-Embedding and EmbeddingGemma are Matryoshka-trained; `all-MiniLM-L6-v2` is **not**, which makes it a useful control.
#
# ### Exercise 4.3: truncate and re-normalise

# %%
def truncate_and_renormalise(emb, dim):
    """Keep the first `dim` columns and rescale each row to unit length."""
    ...


# %%
# Check cell
_x = l2_normalize(np.random.default_rng(0).normal(size=(5, 32)))
_t = truncate_and_renormalise(_x, 8)
assert _t.shape == (5, 8) and np.allclose(np.linalg.norm(_t, axis=1), 1.0, atol=1e-6)
assert np.allclose(_t, l2_normalize(_x[:, :8]))
print("truncate_and_renormalise works.")

# %% [markdown]
# ### Experiment: how much does truncation cost?
# We use a **subset of SciFact** (scientific claims retrieving abstracts) so that slow models stay affordable. It keeps some queries, all their relevant documents, and a number of random distractors. Scores on a subset are higher than on the full set (fewer distractors), so only compare settings *with each other*.
#
# The next cell shrinks itself on CPU. On a GPU (for example the university server) set larger numbers.

# %%
corpus_full, queries_full, qrels_full = load_scifact("test")
if DEVICE == "cpu":
    N_Q, N_DIST, MAX_LEN = 60, 300, 256
else:
    N_Q, N_DIST, MAX_LEN = 150, 2000, 512
corpus, queries, qrels = make_subset(corpus_full, queries_full, qrels_full, n_queries=N_Q, n_distractors=N_DIST, seed=0)
doc_ids, query_ids = list(corpus), list(queries)
doc_texts, query_texts = [corpus[d] for d in doc_ids], [queries[q] for q in query_ids]
print(f"{len(query_ids)} queries, {len(doc_ids)} documents, truncation at {MAX_LEN} tokens (device: {DEVICE})")


def retrieval_scores(Q, D, ks=(10,)):
    idx, _ = topk_cosine(Q, D, k=max(ks + (10,)))
    rankings = {q: [doc_ids[j] for j in idx[i]] for i, q in enumerate(query_ids)}
    means, _ = evaluate_rankings(rankings, qrels, ks=ks)
    return means


# %% [markdown]
# **Baseline with the small English model** (about a minute on CPU for the first run; cached afterwards).

# %%
mini.max_seq_length = MAX_LEN
t0 = time.time()
Dm = embed_cached(mini, doc_texts, "sf-mini-docs", model_id="all-MiniLM-L6-v2", normalize_embeddings=True, batch_size=32, show_progress_bar=True)
Qm = embed_cached(mini, query_texts, "sf-mini-queries", model_id="all-MiniLM-L6-v2", normalize_embeddings=True, batch_size=32)
print(f"encoding took {time.time() - t0:.1f}s")
print("MiniLM full 384 dims:", {k: round(v, 3) for k, v in retrieval_scores(Qm, Dm).items()})

# %% [markdown]
# **Matryoshka model: heavy cell.** Qwen3-Embedding-0.6B is about 1.2 GB and noticeably slower than MiniLM on CPU (several minutes for the subset). If that is too heavy, replace `MRL_MODEL` with `"google/embeddinggemma-300m"` (accept its licence on Hugging Face first, then `huggingface-cli login`), or skip the cell and read the pattern in the solutions.
#
# Qwen3-Embedding wants an instruction on **queries only**, via the stored prompt named `"query"`.

# %%
MRL_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RUN_MRL = True                      # set False to skip on a slow machine

if RUN_MRL:
    mrl = SentenceTransformer(MRL_MODEL, device=DEVICE)
    mrl.max_seq_length = MAX_LEN
    print("prompts:", list(mrl.prompts))
    t0 = time.time()
    Dq = embed_cached(mrl, doc_texts, "sf-mrl-docs", model_id=MRL_MODEL, normalize_embeddings=True, batch_size=16, show_progress_bar=True)
    Qq = embed_cached(mrl, query_texts, "sf-mrl-queries", model_id=MRL_MODEL, prompt_name="query", normalize_embeddings=True, batch_size=16)
    print(f"encoding took {time.time() - t0:.1f}s | full dimension = {Dq.shape[1]}")

# %%
def dim_sweep(Q, D, dims):
    rows = []
    for d in dims:
        s = retrieval_scores(truncate_and_renormalise(Q, d), truncate_and_renormalise(D, d))
        rows.append({"dim": d, "ndcg@10": round(s["ndcg@10"], 3), "recall@10": round(s["recall@10"], 3), "bytes/vector": d * 4})
    return pd.DataFrame(rows).set_index("dim")


print("Control: MiniLM (not Matryoshka-trained)")
sweep_mini = dim_sweep(Qm, Dm, [384, 256, 128, 64, 32, 16])
display(sweep_mini)
if RUN_MRL:
    print(f"Matryoshka-trained: {MRL_MODEL}")
    sweep_mrl = dim_sweep(Qq, Dq, [d for d in [1024, 512, 256, 128, 64, 32] if d <= Dq.shape[1]])
    display(sweep_mrl)

# %% [markdown]
# **How to read it.** Compare how quickly nDCG@10 falls for each model as you halve the dimension. A Matryoshka-trained model should degrade much more gracefully than the control. Pick the smallest dimension whose quality loss you can tolerate; storage, RAM and search latency fall linearly with it. (Different models, different strengths: do not read the comparison *between* models off this subset, only the *shape* of each curve.)
#
# ## 6. Quantisation: int8 and binary
# Instead of fewer dimensions, store fewer **bits** per dimension.
#
# | Format | Bits/dim | 384-d vector | How |
# |---|---|---|---|
# | float32 | 32 | 1,536 B | baseline |
# | int8 (scalar) | 8 | 384 B | map each dimension's observed range onto 256 buckets; needs a **calibration set** to estimate ranges |
# | binary | 1 | 48 B | keep only the sign of each dimension, pack 8 per byte; compare with Hamming distance (XOR + popcount) |
#
# Binary is 32 times smaller and Hamming distance is extremely fast, but loses precision. The standard fix is **retrieve and rescore**: use binary codes to fetch, say, 5 times more candidates than you need, then re-rank those few with the full-precision query vector against higher-precision document vectors (kept on disk or in cheaper storage). This keeps most of the quality at a fraction of the memory (see the Hugging Face quantisation post in `REFERENCES.md`).
#
# ### Exercise 4.4: binary quantisation and Hamming search by hand

# %%
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)      # bits set in each byte value


def to_binary(emb):
    """Sign bit of each dimension, packed 8 per byte (uint8). Shape (n, dim) -> (n, dim // 8)."""
    ...


def hamming_topk(q_bits, D_bits, k):
    """Indices of the k database codes with smallest Hamming distance to ONE query code."""
    ...


# %%
# Check cell: your codes must match the library's "ubinary" format exactly
try:
    from sentence_transformers.util.quantization import quantize_embeddings        # current location
except ImportError:
    from sentence_transformers.quantization import quantize_embeddings             # older versions

assert np.array_equal(to_binary(Dm), quantize_embeddings(Dm, precision="ubinary")), "should equal the library's ubinary"
Db = to_binary(Dm)
assert Db.shape == (len(Dm), Dm.shape[1] // 8) and Db.dtype == np.uint8
top = hamming_topk(Db[0], Db, 3)
assert top[0] == 0, "a code is at distance 0 from itself"
print("binary quantisation and Hamming search work.")

# %%
def eval_ranked_indices(idx_per_query):
    rankings = {q: [doc_ids[j] for j in idx_per_query[i]] for i, q in enumerate(query_ids)}
    return evaluate_rankings(rankings, qrels, ks=(10,))[0]


# int8: calibrate ranges on the documents, quantise, search by dot product on dequantised vectors
lo, hi = Dm.min(axis=0), Dm.max(axis=0)
scale = (hi - lo) / 255.0 + 1e-12
to_int8 = lambda x: np.clip(np.round((x - lo) / scale) - 128, -128, 127).astype(np.int8)
from_int8 = lambda q: (q.astype(np.float32) + 128) * scale + lo
D_i8 = to_int8(Dm)

results = {}
idx, _ = topk_cosine(Qm, Dm, 10)
results["float32 (exact)"] = (eval_ranked_indices(idx), Dm.nbytes / len(Dm))
idx = np.argsort(-(Qm @ from_int8(D_i8).T), axis=1)[:, :10]
results["int8"] = (eval_ranked_indices(idx), D_i8.nbytes / len(Dm))
Qb = to_binary(Qm)
idx = np.array([hamming_topk(Qb[i], Db, 10) for i in range(len(Qm))])
results["binary (Hamming only)"] = (eval_ranked_indices(idx), Db.nbytes / len(Dm))
RESCORE = 5
rows = []
for i in range(len(Qm)):
    cand = hamming_topk(Qb[i], Db, 10 * RESCORE)                     # cheap candidate generation
    rows.append(cand[np.argsort(-(Dm[cand] @ Qm[i]))[:10]])          # precise rescoring with float vectors
results[f"binary + rescore x{RESCORE}"] = (eval_ranked_indices(np.array(rows)), Db.nbytes / len(Dm))

table = pd.DataFrame({name: {"ndcg@10": round(m["ndcg@10"], 3), "recall@10": round(m["recall@10"], 3), "bytes/vector in the fast index": int(b)}
                      for name, (m, b) in results.items()}).T
table

# %% [markdown]
# **Reading the table.** Expect int8 to be nearly free in quality, binary-only to lose some, and binary with rescoring to recover most of the loss. Note the rescoring step needs the float vectors available (on disk is fine). The library does all of this for you (`encode(precision="int8")`, `quantize_embeddings`, and `semantic_search_faiss`/`usearch` helpers), but now you know what it does.
#
# ### In practice
# - Quantisation and Matryoshka truncation **stack**: for example 256 dims × binary is 32 bytes per vector.
# - Decide with an evaluation (notebook 07), not by default: the loss depends on model and data. Models trained for it (check the card) tolerate it best.

# %% [markdown]
# ## 7. Hosted embedding APIs
# Instead of running a model, you can call a provider (OpenAI, Google, Cohere, Voyage and others). Trade-offs:
#
# | | Local open model | Hosted API |
# |---|---|---|
# | Quality at the top end | very good, free to run, but you need the hardware | often excellent with zero setup |
# | Cost | hardware and your time | pay per input token, ongoing |
# | Privacy | data stays with you | text is sent to a third party |
# | Latency | local; depends on your hardware | network round trip, rate limits |
# | Lock-in | you control the weights | **vectors from different models are incompatible**; changing provider means re-embedding everything |
# | Reproducibility | pin a revision | models are versioned and eventually retired |
#
# The OpenAI documentation (checked December 2026) lists `text-embedding-3-small` (1536 dimensions by default) and `text-embedding-3-large` (3072), both with an 8192-token input limit and a `dimensions` parameter that shortens the output; if you truncate manually instead, you must re-normalise. Pricing is per input token and changes, so read the pricing page.

# %%
RUN_API = False            # set True and export OPENAI_API_KEY to try it. This cell costs a tiny amount of money.


def embed_api(texts, model="text-embedding-3-small", dimensions=None, batch_size=256, max_retries=5):
    """Embed texts through the OpenAI API with batching, retries and backoff. Returns a float32 array."""
    from openai import OpenAI

    client = OpenAI()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for attempt in range(max_retries):
            try:
                kwargs = {"model": model, "input": batch}
                if dimensions:
                    kwargs["dimensions"] = dimensions
                resp = client.embeddings.create(**kwargs)
                out.extend(d.embedding for d in resp.data)
                break
            except Exception as e:                                   # rate limits, transient errors
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
    return np.asarray(out, dtype=np.float32)


if RUN_API:
    api_vecs = embed_api(["hello world", "bonjour le monde"], dimensions=256)
    print(api_vecs.shape, "norms:", np.linalg.norm(api_vecs, axis=1))

# %% [markdown]
# ### In practice with APIs
# - **Cache everything** (as `embed_cached` does). The cheapest embedding call is the one you do not repeat.
# - **Log** model name, dimensions and date with every stored vector; providers retire models.
# - Check for **normalisation** yourself instead of assuming it.
# - Handle **rate limits and partial failures** with batching and exponential backoff, as above.
# - Never send data you are not allowed to send.

# %% [markdown]
# ## 8. A decision procedure you can reuse
#
# 1. **Define the task** precisely: query type, document type, languages, length, scale, latency and budget, privacy limits.
# 2. **Filter by hard constraints**: language, licence, max length, can-it-run-here.
# 3. **Shortlist 2 to 4 models** from the leaderboard's retrieval columns, always including one small cheap baseline and BM25 (notebook 06).
# 4. **Evaluate on your own data** with 50+ real queries (notebook 07). Include your quantisation and truncation options in the comparison, not only model names.
# 5. **Choose the cheapest option within noise of the best**, and write down the decision with the evidence.
# 6. **Version and monitor** (notebook 09). Re-evaluate when the data or the leaders change.
#
# ## Summary
# - Choose by constraints first (language, length, licence, prompts), by leaderboard second, by your own evaluation last and decisively.
# - Prompts, pooling and normalisation are part of the model's contract; `encode_query` and `encode_document` keep code model-agnostic.
# - Matryoshka and quantisation cut cost by large factors; always truncate then re-normalise, and rescore if you go binary.
# - APIs trade control for convenience; vectors from different models are never compatible.
#
# **Next:** notebook 05 takes embeddings you already have and teaches you to explore, visualise, classify and diagnose them.

# %% [markdown]
# ## Solutions
#
# **4.1**
# ```python
# def describe_model(model):
#     return {
#         "dim": model.get_embedding_dimension(),
#         "max_seq_length": model.max_seq_length,
#         "similarity": model.similarity_fn_name,
#         "prompts": list(model.prompts),
#         "modules": [type(m).__name__ for m in model],
#     }
# ```
#
# **4.3**
# ```python
# def truncate_and_renormalise(emb, dim):
#     return l2_normalize(np.asarray(emb)[:, :dim])
# ```
#
# **4.4**
# ```python
# def to_binary(emb):
#     return np.packbits(np.asarray(emb) > 0, axis=1)
#
# def hamming_topk(q_bits, D_bits, k):
#     dist = POPCOUNT[np.bitwise_xor(D_bits, q_bits[None, :])].sum(axis=1)
#     k = min(k, len(dist))
#     part = np.argpartition(dist, k - 1)[:k]
#     return part[np.argsort(dist[part], kind="stable")]
# ```
