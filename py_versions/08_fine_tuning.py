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
# # 08 · Fine-tuning embedding models
# **Time: about 90 minutes.** The training cells are the slow part. On a laptop CPU, with the settings below, expect roughly 10 to 30 minutes per training run; on a GPU, a couple of minutes. This notebook is **GPU-friendly**: if you have access to one (for example the Data Science Lab's DS01 server, if your account has access), run it there and set `ON_GPU = True` in the first code cell.
#
# **Contents**
# 1. Should you fine-tune at all?
# 2. The training objective from scratch: InfoNCE and in-batch negatives
# 3. Data formats and losses
# 4. A cheap alternative: a linear adapter on frozen embeddings
# 5. Full fine-tuning with `SentenceTransformerTrainer`
# 6. Hard negatives
# 7. Matryoshka training
# 8. Pitfalls: forgetting, false negatives, leakage
# 9. Saving, loading, and what to record

# %% [markdown]
# ## 1. Should you fine-tune at all?
# Fine-tuning is the *last* lever to pull, not the first. Work down this ladder and stop when the numbers (notebook 07) are good enough:
#
# | Step | Typical gain | Cost |
# |---|---|---|
# | 1. Use the right prompts and settings (notebook 04) | can be large if you were doing it wrong | minutes |
# | 2. Try a better or larger pretrained model | often large | an hour |
# | 3. Add BM25 hybrid and a reranker (notebook 06) | often large for jargon-heavy data | an afternoon |
# | 4. Fix chunking and data quality (notebook 09) | often large | days |
# | 5. **Fine-tune the embedding model** | large when your domain or notion of "similar" differs from the pretraining data; small otherwise | needs labelled pairs, GPU time, and an evaluation set |
# | 6. Train from scratch | almost never justified | very high |
#
# **When fine-tuning helps:** specialised vocabulary (law, medicine, internal product names); a notion of relevance unlike web search (for example "similar" meaning "same incident", not "same topic"); a language or domain the pretrained model saw little of.
#
# **When it hurts or wastes time:** a few dozen noisy pairs; no held-out evaluation; data that overlaps your test set; a model that already does well.
#
# **Rule of thumb for data:** hundreds of good pairs can already move a small model on a narrow domain; thousands are more comfortable. Treat this as a rough guide, not a law: always measure with a held-out set.

# %%
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from emb_utils import (evaluate_rankings, get_device, load_scifact, make_subset, paired_bootstrap_pvalue, set_seed, topk_cosine)

warnings.filterwarnings("ignore", category=FutureWarning)
set_seed(42)
DEVICE = get_device()
ON_GPU = DEVICE == "cuda"          # set True/False by hand if you like
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Size switches: small on CPU so that the notebook stays usable, larger on GPU.
if ON_GPU:
    MAX_LEN, EPOCHS, BATCH, N_TEST_Q, N_TEST_DIST, N_DEV_Q, N_DEV_DIST = 256, 3, 64, 200, 2000, 100, 1000
else:
    MAX_LEN, EPOCHS, BATCH, N_TEST_Q, N_TEST_DIST, N_DEV_Q, N_DEV_DIST = 128, 2, 32, 100, 600, 50, 300
print(f"device={DEVICE}  max_len={MAX_LEN}  epochs={EPOCHS}  batch={BATCH}")

# %% [markdown]
# ## 2. The training objective from scratch
# Contrastive fine-tuning teaches the model: *a query's vector should be closer to its relevant document than to every other document*.
#
# Take a batch of $B$ (query, positive document) pairs. Embed both sides and L2-normalise. Compute the $B\times B$ matrix of cosine similarities, multiplied by a **scale** $s$ (the inverse of a temperature; Sentence Transformers' default is 20, i.e. temperature 0.05):
#
# $$S_{ij} = s \cdot \cos(q_i, d_j)$$
#
# Row $i$ is a $B$-way classification problem: the correct "class" is column $i$ (the document paired with query $i$). The loss is cross-entropy over each row:
#
# $$\mathcal{L} = -\frac{1}{B}\sum_{i}\log\frac{e^{S_{ii}}}{\sum_{j} e^{S_{ij}}}$$
#
# This is **InfoNCE** (for the in-batch case, `MultipleNegativesRankingLoss` in Sentence Transformers). The other $B-1$ documents in the batch act as **free negatives**: no extra labelling needed, and bigger batches mean more (and harder) negatives, which is why batch size matters so much.
#
# | Component | Role | Typical effect of changing it |
# |---|---|---|
# | scale $s$ (1/temperature) | how sharply the softmax separates scores | too low: weak gradients; too high: instability and over-focus on the hardest negative |
# | batch size $B$ | number of negatives per query | larger is usually better; memory limited (see `CachedMultipleNegativesRankingLoss`) |
# | similarity function | cosine (default) or dot | must match how you will search |
# | negatives | in-batch random, or mined hard negatives | hard negatives often help, but raise the risk of false negatives (section 8) |
#
# ### Exercise 8.1: implement InfoNCE
# Write `info_nce(q, d, scale=20.0)` for two `(B, dim)` tensors (not yet normalised). Return a scalar loss. Then we compare it to the library's own implementation.

# %%
def info_nce(q, d, scale=20.0):
    ...


# %%
# Check cell: against the library's MultipleNegativesRankingLoss on a real model
from sentence_transformers import SentenceTransformer, losses

probe = SentenceTransformer(BASE_MODEL, device=DEVICE)
probe.max_seq_length = MAX_LEN
probe.eval()
qs = ["what is a transformer", "how do vaccines work", "capital of France", "python list sorting"]
ds = ["A transformer is a neural network architecture using attention.", "Vaccines train the immune system to recognise a pathogen.",
      "Paris is the capital and largest city of France.", "Use sorted() or list.sort() to order a list in Python."]
def to_features(model, texts):
    """Tokenise into the feature dict that losses expect (newer versions call it `preprocess`, older ones `tokenize`)."""
    feats = model.preprocess(texts) if hasattr(model, "preprocess") else model.tokenize(texts)
    return {k: v.to(model.device) for k, v in feats.items() if torch.is_tensor(v)}


fq, fd = to_features(probe, qs), to_features(probe, ds)
with torch.no_grad():
    lib_loss = losses.MultipleNegativesRankingLoss(probe, scale=20.0)([fq, fd], None).item()
    eq, ed = probe(fq)["sentence_embedding"], probe(fd)["sentence_embedding"]
    my_loss = float(info_nce(eq, ed, 20.0))
print(f"library: {lib_loss:.6f}   yours: {my_loss:.6f}")
assert abs(lib_loss - my_loss) < 1e-4, "InfoNCE mismatch"

# an easily understood limit: orthonormal embeddings, B=4 -> loss = log(1 + 3 e^{-s})
eye = torch.eye(4, dtype=torch.float64)          # float64: the loss is about 6e-9, below float32 resolution
assert abs(float(info_nce(eye, eye, 20.0)) - float(np.log(1 + 3 * np.exp(-20)))) < 1e-9
print("info_nce matches the library.")

# %% [markdown]
# ### What the loss "sees": scale and batch size
# Reduce the loss for a fixed, imperfect set of embeddings as we change the scale, and see how the loss depends on how many negatives are in the batch.

# %%
rng = np.random.default_rng(0)
dim = 64
base = F.normalize(torch.tensor(rng.normal(size=(512, dim)), dtype=torch.float32), dim=1)
noise = F.normalize(torch.tensor(rng.normal(size=(512, dim)), dtype=torch.float32), dim=1)
pos = F.normalize(base + 0.8 * noise, dim=1)         # positives are noisy copies of the anchors

rows = []
for B in (8, 32, 128, 512):
    for s in (5, 20, 50):
        rows.append({"batch": B, "scale": s, "loss": float(info_nce(base[:B], pos[:B], s))})
pd.DataFrame(rows).pivot(index="batch", columns="scale", values="loss").round(3)

# %% [markdown]
# With more negatives the task is harder, so the loss rises: a larger batch gives a *stricter* training signal for the same model, which is why bigger batches tend to produce better embeddings (and why you cannot compare losses across batch sizes).
#
# ## 3. Data formats and losses
# `SentenceTransformerTrainer` reads a Hugging Face `Dataset`. **Column order matters**, and columns named `label` or `score` are treated as labels. The loss you pick determines the format you need:
#
# | Your data | Typical loss | Notes |
# |---|---|---|
# | (anchor, positive) pairs | `MultipleNegativesRankingLoss` (MNRL) | the workhorse for retrieval; in-batch negatives |
# | (anchor, positive, negative) triplets | MNRL (third column is a hard negative) or `TripletLoss` | MNRL with an explicit negative is usually the stronger choice for retrieval |
# | (sentence1, sentence2, score in 0 to 1) | `CoSENTLoss`, `CosineSimilarityLoss`, `AnglELoss` | for similarity regression (STS-style); not for retrieval |
# | (sentence1, sentence2, label 0 or 1) | `ContrastiveLoss`, `OnlineContrastiveLoss` | classification of pairs |
# | any of the above with a very small batch | `CachedMultipleNegativesRankingLoss` | gradient caching: effectively large batches in limited memory, at some speed cost |
# | any of the above, nested dimensions wanted | wrap with `MatryoshkaLoss` | section 7 |
# | MNRL plus a guide model to filter false negatives | `GISTEmbedLoss` | the guide model removes in-batch "negatives" it thinks are positives |
#
# **Parameters you will see everywhere**
# - `scale` (default 20.0 for MNRL): 1/temperature, as above.
# - `similarity_fct`: `cos_sim` by default.
# - MNRL's batch sampler: use `BatchSamplers.NO_DUPLICATES` (string `"no_duplicates"`), so that no two samples in a batch share a text. Otherwise, a duplicate becomes a false negative (section 8).
#
# ### Building the data from SciFact
# SciFact's **train** split gives query to relevant-abstract judgments. We carve a **development** set out of train for monitoring during training, and keep the **test** split untouched until the end.

# %%
corpus_all, queries_all, qrels_train = load_scifact("train")
_, _, qrels_test = load_scifact("test")
queries_test_ids = set(qrels_test)
print(f"train queries: {len(qrels_train)} | test queries: {len(qrels_test)} | overlap: {len(set(qrels_train) & queries_test_ids)}")

# development split: 20% of training queries held out
rng = np.random.default_rng(1)
train_qids = sorted(qrels_train)
rng.shuffle(train_qids)
n_dev = max(10, int(0.2 * len(train_qids)))
dev_qids, fit_qids = set(train_qids[:n_dev]), train_qids[n_dev:]

pairs = [(queries_all[q], corpus_all[d]) for q in fit_qids for d in qrels_train[q]]
print(f"{len(fit_qids)} training queries -> {len(pairs)} (query, positive) pairs;  {len(dev_qids)} development queries")
print("example pair:\n  Q:", pairs[0][0], "\n  D:", pairs[0][1][:150], "...")

# %% [markdown]
# ### Exercise 8.2: why in-batch duplicates are dangerous
# Some queries have more than one relevant abstract, so the *same query* appears in several pairs. If two such pairs land in the same batch, the second abstract is treated as a negative for the first pair, although it is relevant. Compute, for random batches of size `BATCH`, the expected number of "duplicate anchor" collisions per batch. Complete `collisions_per_batch(pairs, batch_size, n_batches=200, seed=0)`: shuffle, cut into batches, count anchors that occur more than once within a batch (count each extra occurrence), and average over batches.

# %%
def collisions_per_batch(pairs, batch_size, n_batches=200, seed=0):
    ...


# %%
# Check cell
assert collisions_per_batch([("a", "x"), ("a", "y")], batch_size=2, n_batches=5) == 1.0
assert collisions_per_batch([("a", "x"), ("b", "y")], batch_size=2, n_batches=5) == 0.0
print("collisions_per_batch works.")
for b in (8, 32, 128):
    print(f"batch {b:3d}: {collisions_per_batch(pairs, b):.2f} duplicate-anchor collisions per batch (random sampling)")

# %% [markdown]
# That is the problem `BatchSamplers.NO_DUPLICATES` solves: it composes batches so that no text repeats within a batch.
#
# ## Evaluation harness
# We evaluate on **fixed subsets** (so before and after are comparable): 50 or 100 test queries with their relevant documents plus distractors. Per-query metrics let us attach a paired test, as in notebook 07.

# %%
test_corpus_full, test_queries_full, _ = load_scifact("test")
sub_corpus, sub_queries, sub_qrels = make_subset(test_corpus_full, test_queries_full, qrels_test, n_queries=N_TEST_Q, n_distractors=N_TEST_DIST, seed=7)
dev_corpus, dev_queries, dev_qrels = make_subset(corpus_all, queries_all, {q: qrels_train[q] for q in dev_qids}, n_queries=N_DEV_Q, n_distractors=N_DEV_DIST, seed=3)
sub_doc_ids, sub_q_ids = list(sub_corpus), list(sub_queries)
print(f"test subset: {len(sub_q_ids)} queries, {len(sub_doc_ids)} documents | dev subset: {len(dev_queries)} queries, {len(dev_corpus)} documents")


def eval_model(model, q_prompt=None, label=""):
    """Return (mean metrics, per-query metrics) on the held-out test subset."""
    model.max_seq_length = MAX_LEN
    D = model.encode([sub_corpus[d] for d in sub_doc_ids], batch_size=32, normalize_embeddings=True)
    Q = model.encode([sub_queries[q] for q in sub_q_ids], prompt=q_prompt, batch_size=32, normalize_embeddings=True)
    idx, _ = topk_cosine(Q, D, k=100)
    ranks = {q: [sub_doc_ids[j] for j in idx[i]] for i, q in enumerate(sub_q_ids)}
    return evaluate_rankings(ranks, sub_qrels, ks=(10, 100))


t0 = time.time()
base_model = SentenceTransformer(BASE_MODEL, device=DEVICE)
base_means, base_pq = eval_model(base_model)
print(f"baseline in {time.time() - t0:.0f}s:", {k: round(v, 3) for k, v in base_means.items() if k in ("ndcg@10", "recall@10", "mrr@10")})

# %% [markdown]
# ## 4. A cheap alternative: a linear adapter on frozen embeddings
# Before updating 22 million parameters, try updating **one matrix**. Keep the document embeddings fixed (so no re-indexing of the corpus is needed!) and learn a linear map $W$ applied only to **queries**:
#
# $$\tilde q = \text{normalise}(W q)$$
#
# trained with the same InfoNCE loss on (query, positive) pairs, with $W$ initialised to the identity so that training starts from the pretrained behaviour. Benefits: seconds on a CPU, no change to the index, trivially reversible. Limits: it can only re-orient queries, not fix the documents' representation.
#
# ### Exercise 8.3: train the adapter
# Complete `train_query_adapter(Q, D, epochs, lr, batch, scale)`: `Q` and `D` are `(N, dim)` normalised arrays of training queries and their positive documents. Return the learned `(dim, dim)` numpy matrix. Use `info_nce` over minibatches, Adam, and `W = nn.Parameter(torch.eye(dim))`.

# %%
def train_query_adapter(Q, D, epochs=30, lr=1e-3, batch=64, scale=20.0, seed=0):
    ...


# %%
# Encode the frozen embeddings for the training pairs (a few minutes on CPU, cached afterwards)
from emb_utils import embed_cached

base_model.max_seq_length = MAX_LEN
fit_q_texts, fit_d_texts = [p[0] for p in pairs], [p[1] for p in pairs]
Qtr = embed_cached(base_model, fit_q_texts, f"ft8-train-q-{MAX_LEN}", model_id=BASE_MODEL, normalize_embeddings=True, batch_size=32)
Dtr = embed_cached(base_model, fit_d_texts, f"ft8-train-d-{MAX_LEN}", model_id=BASE_MODEL, normalize_embeddings=True, batch_size=32)

# sanity check on a tiny synthetic problem before using it for real
rs = np.random.default_rng(0)
Dsyn = rs.normal(size=(200, 16)).astype("float32")
Dsyn /= np.linalg.norm(Dsyn, axis=1, keepdims=True)
R = np.linalg.qr(rs.normal(size=(16, 16)))[0].astype("float32")                # hidden rotation
Qsyn = Dsyn @ R
Qsyn /= np.linalg.norm(Qsyn, axis=1, keepdims=True)
W_syn = train_query_adapter(Qsyn, Dsyn, epochs=200, lr=1e-2, batch=64)
before = float(np.mean(np.sum(Qsyn * Dsyn, axis=1)))
after_q = Qsyn @ W_syn.T
after_q /= np.linalg.norm(after_q, axis=1, keepdims=True)
after = float(np.mean(np.sum(after_q * Dsyn, axis=1)))
print(f"synthetic: mean cosine to the true document {before:.3f} -> {after:.3f}")
assert after > before + 0.2, "the adapter should recover most of a hidden rotation"

# %%
W = train_query_adapter(Qtr, Dtr, epochs=30, lr=1e-3)


def eval_with_adapter(model, W):
    model.max_seq_length = MAX_LEN
    D = model.encode([sub_corpus[d] for d in sub_doc_ids], batch_size=32, normalize_embeddings=True)
    Q = model.encode([sub_queries[q] for q in sub_q_ids], batch_size=32, normalize_embeddings=True) @ W.T
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    idx, _ = topk_cosine(Q, D, k=100)
    return evaluate_rankings({q: [sub_doc_ids[j] for j in idx[i]] for i, q in enumerate(sub_q_ids)}, sub_qrels, ks=(10, 100))


adapter_means, adapter_pq = eval_with_adapter(base_model, W)
print({k: round(v, 3) for k, v in adapter_means.items() if k in ("ndcg@10", "recall@10", "mrr@10")})

# %% [markdown]
# ## 5. Full fine-tuning with `SentenceTransformerTrainer`
# Now the standard path. The pieces:
#
# | Piece | Purpose |
# |---|---|
# | `SentenceTransformer(...)` | the model to update |
# | `Dataset` | `anchor`, `positive` columns (and optionally `negative`) |
# | loss | `MultipleNegativesRankingLoss(model, scale=20.0)` |
# | `SentenceTransformerTrainingArguments` | all the hyperparameters (below) |
# | `InformationRetrievalEvaluator` | measures retrieval quality on the development set during training |
# | `SentenceTransformerTrainer` | runs the loop |
#
# **Key training arguments**
#
# | Argument | Meaning | Reasonable starting point |
# |---|---|---|
# | `num_train_epochs` | passes over the data | 1 to 4 for small datasets; more risks overfitting |
# | `per_device_train_batch_size` | the number of pairs per batch (and negatives per query) | as large as memory allows |
# | `learning_rate` | step size | about `2e-5` is a common start for small encoders; lower (`1e-5`) for larger or when forgetting is a concern |
# | `warmup_steps` | warm-up length. In transformers v5+ a float below 1 means a *fraction* of all steps (older versions used a separate `warmup_ratio`, now deprecated); an integer means a step count | `0.1` |
# | `lr_scheduler_type` | decay shape | default (linear) is fine |
# | `weight_decay` | regularisation | 0 to 0.01 |
# | `fp16` / `bf16` | mixed precision (GPU) | `bf16=True` on recent NVIDIA GPUs, else `fp16=True`; never on CPU |
# | `batch_sampler` | how batches are formed | `BatchSamplers.NO_DUPLICATES` for MNRL |
# | `eval_strategy`, `eval_steps` | when the evaluator runs | `"epoch"` for small runs |
# | `save_strategy`, `load_best_model_at_end`, `metric_for_best_model` | checkpointing | keep best by dev nDCG |
# | `prompts` | per-column or per-dataset prompts to prepend | needed for models that expect instructions (notebook 04) |
# | `seed`, `data_seed` | reproducibility | fix both |
# | `report_to` | logging backends | `"none"` here; `"tensorboard"` or `"wandb"` in real projects |
#
# Also the model's own `max_seq_length`: training cost grows with it.

# %%
from datasets import Dataset
from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.training_args import BatchSamplers

try:
    from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
except ImportError:
    from sentence_transformers.evaluation import InformationRetrievalEvaluator

train_ds = Dataset.from_dict({"anchor": fit_q_texts, "positive": fit_d_texts})
dev_evaluator = InformationRetrievalEvaluator(
    queries=dev_queries, corpus=dev_corpus, relevant_docs={q: set(r) for q, r in dev_qrels.items()},
    ndcg_at_k=[10], mrr_at_k=[10], name="dev", show_progress_bar=False, write_csv=False)


def make_args(out_dir, epochs=EPOCHS, batch=BATCH, lr=2e-5):
    return SentenceTransformerTrainingArguments(
        output_dir=out_dir, num_train_epochs=epochs, per_device_train_batch_size=batch, per_device_eval_batch_size=batch,
        learning_rate=lr, warmup_steps=0.1, weight_decay=0.0,          # a float below 1 is a ratio of total steps (transformers v5+)
        fp16=False, bf16=bool(ON_GPU and torch.cuda.is_bf16_supported()),
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="epoch", save_strategy="no", logging_steps=10, seed=42, data_seed=42, report_to="none")


def fine_tune(train_dataset, loss_builder, out_dir, **kw):
    set_seed(42)
    model = SentenceTransformer(BASE_MODEL, device=DEVICE)
    model.max_seq_length = MAX_LEN
    trainer = SentenceTransformerTrainer(model=model, args=make_args(out_dir, **kw), train_dataset=train_dataset,
                                         loss=loss_builder(model), evaluator=dev_evaluator)
    t0 = time.time()
    trainer.train()
    print(f"trained in {time.time() - t0:.0f}s")
    return model, trainer


# %%
model_mnrl, trainer_mnrl = fine_tune(train_ds, lambda m: losses.MultipleNegativesRankingLoss(m, scale=20.0), "cache/ft-mnrl")
ft_means, ft_pq = eval_model(model_mnrl)

# %%
results = pd.DataFrame({"pretrained": base_means, "query adapter (section 4)": adapter_means, "fine-tuned MNRL": ft_means}).T
display(results[["ndcg@10", "mrr@10", "recall@10", "recall@100"]].round(3))

v_ft, v_base = [ft_pq["ndcg@10"][q] for q in sub_q_ids], [base_pq["ndcg@10"][q] for q in sub_q_ids]
print(f"fine-tuned minus pretrained, nDCG@10: {np.mean(v_ft) - np.mean(v_base):+.3f}   paired bootstrap p = {paired_bootstrap_pvalue(v_ft, v_base):.4f}")

# %% [markdown]
# **Reading the result.** Look at three things: the mean gain, its paired p-value (notebook 07), and how many queries got better versus worse. A small dataset like this yields modest, noisy gains, and that is the realistic picture: a few hundred pairs rarely transform a model that is already trained on a lot of web data. Large gains tend to appear when your domain differs more strongly from the pretraining data.
#
# ### Training curves
# `trainer.state.log_history` holds the loss and evaluation logs.

# %%
hist = pd.DataFrame(trainer_mnrl.state.log_history)
loss_rows = hist[hist["loss"].notna()] if "loss" in hist else pd.DataFrame()
eval_rows = hist[[c for c in hist.columns if c.startswith("eval_")] + ["epoch"]].dropna(subset=[c for c in hist.columns if c.startswith("eval_")][:1]) if any(c.startswith("eval_") for c in hist.columns) else pd.DataFrame()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
if len(loss_rows):
    ax[0].plot(loss_rows["step"], loss_rows["loss"], marker="o")
    ax[0].set_title("training loss")
    ax[0].set_xlabel("step")
ndcg_cols = [c for c in eval_rows.columns if "ndcg@10" in c]
if len(eval_rows) and ndcg_cols:
    ax[1].plot(eval_rows["epoch"], eval_rows[ndcg_cols[0]], marker="o")
    ax[1].set_title("development nDCG@10")
    ax[1].set_xlabel("epoch")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Hard negatives
# In-batch negatives are mostly *easy*: a random abstract is rarely confusable with the query. The model learns more from **hard negatives**: documents that rank high for the query but are not relevant. `mine_hard_negatives` embeds the corpus, retrieves the top candidates for each query with the current model, and keeps those that pass filters.
#
# | Parameter | Meaning | Why it matters |
# |---|---|---|
# | `range_min`, `range_max` | which *ranks* of the candidate list to sample from | skipping the very top ranks (for example `range_min=5`) avoids the likeliest false negatives |
# | `max_score`, `min_score` | similarity bounds | `max_score` excludes candidates *too* similar to the query |
# | `absolute_margin`, `relative_margin` | the negative must be this much less similar than the positive | a margin keeps near-duplicates of the positive out |
# | `num_negatives` | negatives per pair | 1 for triplets; more create more rows |
# | `sampling_strategy` | `"top"` (hardest first) or `"random"` | `"random"` among the allowed range is a gentler default |
# | `cross_encoder` | optional second opinion to filter | a reranker can veto candidates it scores as relevant |
# | `output_format` | `"triplet"`, `"n-tuple"`, `"labeled-pair"`, `"labeled-list"` | choose by the loss you will use |
# | `corpus` | extra documents to mine from | defaults to the positives themselves; pass your full corpus for harder, more realistic negatives |
# | `use_faiss` | faster search for large corpora | on for big data |
#
# With a *mined* triplet dataset, MNRL treats the third column as an extra negative for each anchor, on top of the in-batch ones.

# %%
from sentence_transformers.util import mine_hard_negatives

hn_corpus = list(corpus_all.values())                       # all documents as the mining pool
mined = mine_hard_negatives(
    train_ds, base_model, anchor_column_name="anchor", positive_column_name="positive", corpus=hn_corpus,
    range_min=5, range_max=40, relative_margin=0.05, num_negatives=1, sampling_strategy="random",
    batch_size=64, output_format="triplet", use_faiss=False, verbose=True)
print(mined)
print("columns:", mined.column_names)
assert len(mined) > 0, "No negative passed the filters: widen range_max, lower range_min, or loosen the margins."

# %%
model_hn, trainer_hn = fine_tune(mined, lambda m: losses.MultipleNegativesRankingLoss(m, scale=20.0), "cache/ft-mnrl-hn")
hn_means, hn_pq = eval_model(model_hn)
results = pd.DataFrame({"pretrained": base_means, "query adapter": adapter_means, "fine-tuned MNRL": ft_means, "fine-tuned MNRL + hard negatives": hn_means}).T
display(results[["ndcg@10", "mrr@10", "recall@10", "recall@100"]].round(3))

# %% [markdown]
# ### Exercise 8.4: read the negatives
# Print 5 mined triplets next to the anchor (below) and decide for each whether the negative really is irrelevant. Count how many look like **false negatives** (relevant or arguably relevant). In many domains this fraction is not small, and it is the main risk of hard-negative mining. Write down what filter (`range_min`, `max_score`, margins, a `cross_encoder`) you would add.

# %%
for r in mined.select(range(min(5, len(mined)))):
    print("ANCHOR  :", r["anchor"])
    print("POSITIVE:", r["positive"][:160].replace("\n", " "), "...")
    print("NEGATIVE:", r["negative"][:160].replace("\n", " "), "...\n")

# %% [markdown]
# ## 7. Matryoshka training
# To get embeddings that stay good when **truncated** (notebook 04), wrap the loss. The wrapper applies the base loss to several prefix sizes of the embedding and sums them (with optional weights):
#
# ```python
# base_loss = losses.MultipleNegativesRankingLoss(model)
# loss = losses.MatryoshkaLoss(model, base_loss, matryoshka_dims=[384, 256, 128, 64], matryoshka_weights=[1, 1, 1, 1])
# ```
#
# | Parameter | Meaning |
# |---|---|
# | `matryoshka_dims` | the prefix sizes to train, largest first and usually the full dimension |
# | `matryoshka_weights` | importance of each size (default: equal) |
# | `n_dims_per_step` | train only a random subset of the dims each step, to save compute (`-1` means all) |
#
# Evaluate by truncating and **re-normalising** (`truncate_dim=` in `encode`, or notebook 04's helper). The cell below trains a Matryoshka version and compares retrieval at several dimensions.

# %%
FULL_DIM = base_model.get_embedding_dimension()
DIMS = [d for d in (384, 256, 128, 64) if d <= FULL_DIM]
if FULL_DIM not in DIMS:
    DIMS = [FULL_DIM] + DIMS                        # always train the full size too
print("Matryoshka dims:", DIMS)
model_mrl, _ = fine_tune(train_ds, lambda m: losses.MatryoshkaLoss(m, losses.MultipleNegativesRankingLoss(m), matryoshka_dims=DIMS), "cache/ft-mrl")


def eval_truncated(model, dim):
    model.max_seq_length = MAX_LEN
    D = model.encode([sub_corpus[d] for d in sub_doc_ids], batch_size=32, normalize_embeddings=True, truncate_dim=dim)
    Q = model.encode([sub_queries[q] for q in sub_q_ids], batch_size=32, normalize_embeddings=True, truncate_dim=dim)
    idx, _ = topk_cosine(Q, D, k=10)
    m, _ = evaluate_rankings({q: [sub_doc_ids[j] for j in idx[i]] for i, q in enumerate(sub_q_ids)}, sub_qrels, ks=(10,))
    return m["ndcg@10"]


mrl_table = pd.DataFrame({"fine-tuned plain": {d: eval_truncated(model_mnrl, d) for d in DIMS},
                          "fine-tuned Matryoshka": {d: eval_truncated(model_mrl, d) for d in DIMS}})
mrl_table.index.name = "dims"
mrl_table.round(3)

# %% [markdown]
# ## 8. Pitfalls
#
# ### 8.1 Catastrophic forgetting
# Fine-tuning on a narrow domain can degrade general ability. **Always** check a general benchmark before and after. Below: STS-B validation, Spearman correlation of cosine similarity with human similarity scores.

# %%
from datasets import load_dataset

try:
    from sentence_transformers.sentence_transformer.evaluation import EmbeddingSimilarityEvaluator
except ImportError:
    from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator

stsb = load_dataset("sentence-transformers/stsb", split="validation").select(range(500))
sts_eval = EmbeddingSimilarityEvaluator(stsb["sentence1"], stsb["sentence2"], stsb["score"], name="stsb", show_progress_bar=False, write_csv=False)
for name, m in {"pretrained": base_model, "fine-tuned MNRL": model_mnrl, "fine-tuned MNRL + hard negatives": model_hn}.items():
    out = sts_eval(m)
    print(f"{name:34s}", {k: round(float(v), 3) for k, v in out.items() if "spearman_cosine" in k})

# %% [markdown]
# A moderate drop on a *different* task is normal and usually acceptable if your target task improves substantially; a large drop is a warning that the learning rate is too high, the training too long, or the data too narrow. Mitigations: lower learning rate, fewer epochs, mixing in general-purpose data, or keeping the original model as a fallback and combining both with hybrid search.
#
# ### 8.2 False negatives
# Anything in the batch (or mined) that is *actually relevant* but labelled negative pushes the model away from correct answers. Sources: duplicate anchors (exercise 8.2), near-duplicate documents, synonymous documents, aggressive hard-negative mining. Remedies: `NO_DUPLICATES` sampler, deduplicate the corpus, `range_min`, margins, a cross-encoder filter, or `GISTEmbedLoss`.
#
# ### 8.3 Leakage
# - The development and test sets must not share queries or *positive documents* with the training set when you want to measure generalisation to new documents. Here, queries are disjoint, but the **corpus is shared** (as in the benchmark itself); that matches deployment where the corpus is fixed and queries are new, but it would overstate performance if new documents arrive over time. Decide which situation you are in.
# - Tuning hyperparameters repeatedly against the test set is leakage too. Use the development set for decisions, the test set once.
# - Check that your training data does not contain your evaluation queries (or paraphrases of them).
#
# ### 8.4 Asymmetric inputs
# If your model expects prompts (query instructions), apply the *same* prompts in training (`prompts=` in the training arguments) and at inference, or the fine-tuning teaches the model a distribution you never use.
#
# ### 8.5 Overfitting small data
# Watch the development metric across epochs. If it peaks at epoch 1 and falls, stop at epoch 1. With few pairs, prefer the adapter (section 4) or a few steps at a low learning rate.
#
# ## 9. Saving, loading, and what to record
# A fine-tuned model is a directory. Treat it like any other artefact: version it, and record what produced it.

# %%
OUT = Path("cache/finetuned-minilm-scifact")
model_mnrl.save_pretrained(str(OUT))
reloaded = SentenceTransformer(str(OUT), device=DEVICE)
a = model_mnrl.encode(["a test sentence"], normalize_embeddings=True)
b = reloaded.encode(["a test sentence"], normalize_embeddings=True)
print("round trip identical:", np.allclose(a, b, atol=1e-5), "| files:", sorted(p.name for p in OUT.iterdir())[:8])

# %% [markdown]
# **Record with every model** (a short `MODEL_NOTES.md` next to it is enough): base model and revision; training data source and size and date; loss and every hyperparameter above; seed; evaluation set, metrics before and after, and the STS-style forgetting check; library versions (`sentence_transformers.__version__`, `torch.__version__`); the prompts used. **Any change of embedding model means re-embedding the whole corpus**: plan for this (notebook 09).
#
# To share the model, `model.push_to_hub("name")` after `huggingface-cli login` (private repositories are possible). Do not upload models trained on private data to public repositories.
#
# ### Running this on a GPU server
# If you use a remote GPU machine (for example a lab server with a container setup), the notebook needs no changes except the first cell's size switches (they key off `torch.cuda.is_available()`). Things to check: that the CUDA build of PyTorch is installed (`torch.cuda.is_available()`), that the cache and output directories are on a disk with space, and that you copy the saved model directory back. For long runs, convert the training cell into a script and run it under `tmux` or a job scheduler, rather than depending on a notebook session staying alive.

# %% [markdown]
# ## Summary
# - InfoNCE with in-batch negatives is cross-entropy on a scaled similarity matrix; batch size and scale are its main knobs.
# - Climb the ladder first: prompts, better model, hybrid, reranker, chunking; fine-tune last.
# - A linear query adapter is a minutes-long experiment that needs no re-indexing.
# - Use a development set for decisions, a test set once, and a forgetting check for generality.
# - Hard negatives help, until they are false negatives. Read them.
# - Any model change forces a re-embed.
#
# **Next:** notebook 09 puts everything into one search system over a folder of your own documents.

# %% [markdown]
# ## Solutions
#
# **8.1**
# ```python
# def info_nce(q, d, scale=20.0):
#     q, d = F.normalize(q, dim=1), F.normalize(d, dim=1)
#     logits = scale * q @ d.T
#     labels = torch.arange(len(q), device=q.device)
#     return F.cross_entropy(logits, labels)
# ```
#
# **8.2**
# ```python
# def collisions_per_batch(pairs, batch_size, n_batches=200, seed=0):
#     rng = np.random.default_rng(seed)
#     totals = []
#     for _ in range(n_batches):
#         idx = rng.choice(len(pairs), size=min(batch_size, len(pairs)), replace=False)
#         anchors = [pairs[i][0] for i in idx]
#         totals.append(len(anchors) - len(set(anchors)))
#     return float(np.mean(totals))
# ```
#
# **8.3**
# ```python
# def train_query_adapter(Q, D, epochs=30, lr=1e-3, batch=64, scale=20.0, seed=0):
#     torch.manual_seed(seed)
#     Qt, Dt = torch.tensor(Q, dtype=torch.float32), torch.tensor(D, dtype=torch.float32)
#     dim = Qt.shape[1]
#     W = torch.nn.Parameter(torch.eye(dim))
#     opt = torch.optim.Adam([W], lr=lr)
#     n = len(Qt)
#     for _ in range(epochs):
#         perm = torch.randperm(n)
#         for i in range(0, n, batch):
#             idx = perm[i:i + batch]
#             if len(idx) < 2:
#                 continue
#             loss = info_nce(Qt[idx] @ W.T, Dt[idx], scale)
#             opt.zero_grad()
#             loss.backward()
#             opt.step()
#     return W.detach().numpy()
# ```
