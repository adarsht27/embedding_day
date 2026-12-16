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
# # 07 · Evaluation: turning "it feels better" into a defensible claim
# **Time: about 60 minutes.** The first run encodes the full SciFact corpus (5,183 abstracts) with two models: roughly 5 to 15 minutes on a laptop CPU, a minute or two on a GPU. Everything is cached afterwards.
#
# This is where professionals spend most of their time. A tutorial shows one model returning plausible neighbours; a project needs to know *whether version B beats version A, by how much, with what confidence, and where it fails*.
#
# **Contents**
# 1. The evaluation ladder and how to build a golden set
# 2. Retrieval metrics, implemented by you
# 3. Running several systems on a real benchmark
# 4. Statistics: confidence intervals and significance
# 5. Error analysis
# 6. Behavioural tests for embedding quirks (negation, numbers, entities)
# 7. Cross-checking with the library's evaluator, and MTEB
# 8. Choosing a similarity threshold
# 9. Making evaluation a habit: an experiment log

# %%
import json
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from emb_utils import (bootstrap_ci, embed_cached, evaluate_rankings, get_device, l2_normalize, load_scifact,
                       mrr_at_k, ndcg_at_k, paired_bootstrap_pvalue, recall_at_k, set_seed, topk_cosine)

set_seed(42)
DEVICE = get_device()
np.set_printoptions(precision=3, suppress=True, linewidth=120)

# %% [markdown]
# ## 1. The evaluation ladder
#
# | Level | Question | Example | Cost |
# |---|---|---|---|
# | **Intrinsic** | Is the vector space sensible? | analogies, STS correlation, anisotropy (notebooks 02 and 05) | tiny |
# | **Behavioural** | Does it handle known tricky cases? | negation, numbers, typos, entity swaps (section 6) | small |
# | **Retrieval (offline)** | Does the right document come back? | recall@k, nDCG@10, MRR on a labelled query set | medium: needs labels |
# | **Downstream** | Does the whole product work? | answer correctness in RAG, task success | larger |
# | **Online** | Do real users benefit? | A/B tests, click-through, reformulation rate | largest |
#
# Each level catches problems the cheaper ones miss, and each is only trustworthy if the level below is healthy.
#
# ### Building a golden set (the part nobody wants to do, and the most valuable)
# A **golden set** is a list of `(query, relevant document ids)` pairs from *your* domain.
#
# | Source | Quality | Notes |
# |---|---|---|
# | Real queries from logs, labelled by domain experts | best | start with 50 to 200 queries; a day of annotation beats a week of tuning |
# | Queries written by subject experts | good | they know which documents *should* answer which question |
# | **Synthetic**: an LLM writes a question for each chunk | cheap, scalable | biased towards the wording of the chunk (so it flatters lexical retrieval); always spot-check 50 by hand |
# | Pooling | good for finding more judgments | take top-k from several different systems, judge the union, so that you do not only reward the retriever that labelled the data |
#
# **How many queries?** Section 4 shows how confidence intervals shrink with the number of queries; as a rough habit, fewer than about 100 queries will not distinguish systems that differ by a couple of points.
#
# **Hold-out discipline.** Tune on a *development* set; report on a *test* set you looked at once. Otherwise you are measuring your own overfitting.

# %% [markdown]
# ## 2. Retrieval metrics, implemented by you
# Given a ranked list of document ids for a query and the set of relevant ids:
#
# | Metric | Definition | Answers | Use it when |
# |---|---|---|---|
# | **Recall@k** | relevant docs in top $k$ / all relevant docs | "did we *find* the answers?" | candidate generation for RAG or rerankers: the ceiling for later stages |
# | **Precision@k** | relevant docs in top $k$ / $k$ | "how much of what we show is useful?" | users read the whole first page |
# | **MRR@k** | mean of $1/\text{rank}$ of the *first* relevant doc (0 if none in top $k$) | "how quickly does the first good answer appear?" | one right answer is enough (QA, navigation) |
# | **AP@k** | mean of precision at each rank where a relevant doc appears | order-sensitive summary of precision and recall | several relevant docs matter |
# | **nDCG@k** | discounted cumulative gain / ideal DCG, gains discounted by $\log_2(\text{rank}+1)$ | graded relevance and position | the default ranking-quality metric; supports "highly relevant" vs "somewhat relevant" |
#
# ### Exercise 7.1: implement precision@k and average precision
# (Recall, MRR and nDCG are given in `emb_utils`; read them and check you understand each line.)

# %%
def precision_at_k(ranked, relevant, k):
    """ranked: list of ids, best first. relevant: set of ids."""
    ...


def average_precision(ranked, relevant, k=None):
    """AP: sum over ranks r (where ranked[r-1] is relevant) of precision@r, divided by min(k, |relevant|) (or |relevant| if k is None)."""
    ...


# %%
# Check cell, with hand-computed values
ranked = ["d1", "d2", "d3", "d4"]
relevant = {"d1", "d3"}
assert precision_at_k(ranked, relevant, 2) == 0.5
assert precision_at_k(ranked, relevant, 4) == 0.5
assert abs(average_precision(ranked, relevant) - (1 / 1 + 2 / 3) / 2) < 1e-12        # hits at rank 1 and 3
assert average_precision(["x", "y"], {"a"}) == 0.0
rel_graded = {"d1": 2, "d3": 1}
print("recall@2 =", recall_at_k(ranked, rel_graded, 2), "| mrr =", mrr_at_k(ranked, rel_graded, 10), "| ndcg@4 =", round(ndcg_at_k(ranked, rel_graded, 4), 4))
print("precision_at_k and average_precision work.")

# %% [markdown]
# ## 3. Several systems on a real benchmark
# **SciFact** (BEIR): scientific claims, each paired with the abstracts that support or refute it. We use the whole test split: 300 queries over 5,183 abstracts. Four systems:
#
# 1. **BM25** (sparse baseline; never skip it)
# 2. **MiniLM** (small general-purpose dense model, 256-token limit)
# 3. **BGE-small** (a stronger small model with a query instruction and a 512-token limit)
# 4. **Hybrid**: BM25 + BGE-small fused with RRF

# %%
corpus, queries, qrels = load_scifact("test")
doc_ids, query_ids = list(corpus), list(queries)
doc_texts, query_texts = [corpus[d] for d in doc_ids], [queries[q] for q in query_ids]
print(f"{len(query_ids)} queries | {len(doc_ids)} documents | relevant docs per query: mean {np.mean([len(v) for v in qrels.values()]):.2f}")
print("example query:", query_texts[0])

# %%
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

TOP = 100
tokenise = lambda text: re.findall(r"\w+", text.lower())

# --- BM25
t0 = time.time()
bm25 = BM25Okapi([tokenise(t) for t in doc_texts], k1=1.5, b=0.75)
systems = {"BM25": {q: [doc_ids[j] for j in np.argsort(-bm25.get_scores(tokenise(queries[q])))[:TOP]] for q in query_ids}}
print(f"BM25 done in {time.time() - t0:.0f}s")

# --- dense systems
EMB = {}


def dense_system(model_name, label, q_prompt=None, max_len=None, batch_size=32):
    model = SentenceTransformer(model_name, device=DEVICE)
    if max_len:
        model.max_seq_length = max_len
    D = embed_cached(model, doc_texts, f"sf7-{label}-docs", model_id=model_name, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=True)
    Q = embed_cached(model, query_texts, f"sf7-{label}-queries", model_id=model_name, prompt=q_prompt, normalize_embeddings=True, batch_size=batch_size)
    EMB[label] = (Q, D)
    idx, _ = topk_cosine(Q, D, k=TOP)
    return {q: [doc_ids[j] for j in idx[i]] for i, q in enumerate(query_ids)}


systems["MiniLM"] = dense_system("sentence-transformers/all-MiniLM-L6-v2", "minilm")
systems["BGE-small"] = dense_system("BAAI/bge-small-en-v1.5", "bge", q_prompt="Represent this sentence for searching relevant passages: ")


# %%
def rrf(rankings, k=60, top=None):
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores, key=scores.get, reverse=True)
    return fused[:top] if top else fused


systems["Hybrid (BM25 + BGE)"] = {q: rrf([systems["BM25"][q], systems["BGE-small"][q]], top=TOP) for q in query_ids}

results, per_query = {}, {}
for name, rk in systems.items():
    means, pq = evaluate_rankings(rk, qrels, ks=(1, 10, 100))
    results[name], per_query[name] = means, pq
pd.DataFrame(results).T[["ndcg@10", "mrr@10", "recall@10", "recall@100"]].round(3)

# %% [markdown]
# A table of means is where amateurs stop. Next we ask: **are these differences real?**
#
# ## 4. Statistics: confidence intervals and significance
# Each query is a sample from the population of queries you care about. The mean over 300 queries has uncertainty. A **bootstrap** estimates it by resampling queries with replacement many times and looking at the spread of the resulting means.
#
# For comparing two systems, use a **paired** test (same queries for both), which is far more powerful than comparing two intervals.

# %%
METRIC = "ndcg@10"
rows = []
for name in systems:
    vals = [per_query[name][METRIC][q] for q in query_ids]
    lo, hi = bootstrap_ci(vals)
    rows.append({"system": name, METRIC: np.mean(vals), "95% CI low": lo, "95% CI high": hi})
ci_table = pd.DataFrame(rows).set_index("system").round(3)
display(ci_table)

fig, ax = plt.subplots(figsize=(6, 2.8))
ax.errorbar(ci_table[METRIC], range(len(ci_table)), xerr=[ci_table[METRIC] - ci_table["95% CI low"], ci_table["95% CI high"] - ci_table[METRIC]], fmt="o", capsize=4)
ax.set_yticks(range(len(ci_table)))
ax.set_yticklabels(ci_table.index)
ax.set_xlabel(f"{METRIC} with 95% bootstrap CI")
plt.tight_layout()
plt.show()

# %%
def get_vals(name, metric=METRIC):
    return [per_query[name][metric][q] for q in query_ids]


pairs = [("BGE-small", "MiniLM"), ("BGE-small", "BM25"), ("Hybrid (BM25 + BGE)", "BGE-small"), ("Hybrid (BM25 + BGE)", "BM25")]
for a, b in pairs:
    diff = np.mean(get_vals(a)) - np.mean(get_vals(b))
    p = paired_bootstrap_pvalue(get_vals(a), get_vals(b))
    print(f"{a:22s} - {b:10s} = {diff:+.3f}   paired bootstrap p = {p:.4f}")

# %% [markdown]
# ### Exercise 7.2: wins, losses and a sign test
# Averages hide *how* a system is better: a few big wins, or many small ones? Write `win_loss_tie(a_vals, b_vals, tol)` returning counts of queries where A is better, worse, or equal (within `tol`). Then apply `scipy.stats.binomtest` to wins vs losses (ties dropped), which tests "wins and losses are equally likely".

# %%
def win_loss_tie(a_vals, b_vals, tol=1e-9):
    ...


# %%
# Check cell
assert win_loss_tie([1, 2, 3, 3], [0, 2, 4, 3]) == (1, 1, 2)
print("win_loss_tie works.")

# %%
for a, b in pairs:
    w, l, t = win_loss_tie(get_vals(a), get_vals(b))
    p = binomtest(w, w + l, 0.5).pvalue if w + l else 1.0
    print(f"{a:22s} vs {b:10s}: wins={w:3d} losses={l:3d} ties={t:3d}  sign-test p={p:.4f}")

# %% [markdown]
# ### How many queries do I need?
# Subsample the queries and watch the confidence interval of the *difference* between two systems.

# %%
a_vals, b_vals = np.array(get_vals("BGE-small")), np.array(get_vals("MiniLM"))
rng = np.random.default_rng(0)
sizes = [n for n in (20, 40, 80, 160, len(query_ids)) if n <= len(query_ids)]
widths = []
for n in sizes:
    ci_w = []
    for _ in range(30):
        idx = rng.choice(len(query_ids), size=n, replace=False)
        lo, hi = bootstrap_ci(a_vals[idx] - b_vals[idx], n_boot=500)
        ci_w.append(hi - lo)
    widths.append(np.mean(ci_w))
plt.plot(sizes, widths, marker="o")
plt.xlabel("number of evaluation queries")
plt.ylabel("mean width of 95% CI of the difference")
plt.show()

# %% [markdown]
# The interval narrows roughly with $1/\sqrt{n}$: to halve the uncertainty you need four times the queries. If the true gap between two options is smaller than your interval, **you cannot tell them apart**, and the cheaper option wins by default.
#
# ## 5. Error analysis: read the failures
# Aggregate numbers say *how much*; reading failures says *why*, and what to fix. Look at queries where the best system's first relevant result is below rank 10.

# %%
BEST = "Hybrid (BM25 + BGE)"


def first_relevant_rank(ranked, rel):
    for i, d in enumerate(ranked, start=1):
        if rel.get(d, 0) > 0:
            return i
    return None


fails = [q for q in query_ids if (first_relevant_rank(systems[BEST][q], qrels[q]) or 10_000) > 10]
print(f"{BEST}: {len(fails)} of {len(query_ids)} queries ({len(fails) / len(query_ids):.0%}) have no relevant document in the top 10\n")
for q in fails[:4]:
    rel_doc = next(iter(qrels[q]))
    top1 = systems[BEST][q][0]
    print("QUERY       :", queries[q])
    print("RELEVANT    :", corpus[rel_doc][:230].replace("\n", " "), f"... (rank {first_relevant_rank(systems[BEST][q], qrels[q])})")
    print("TOP RETURNED:", corpus[top1][:230].replace("\n", " "), "...\n")

# %% [markdown]
# ### Exercise 7.3: classify the failures
# Read at least 10 failures (change the slice above). For each, decide the most likely cause and tag it. Typical categories:
#
# | Tag | Meaning | Fix |
# |---|---|---|
# | `vocab` | the query uses different words than the document | better or domain-adapted model, query expansion |
# | `entity/number` | a specific name, number or unit decides relevance | hybrid with BM25, metadata, reranker |
# | `truncation` | the evidence is beyond the model's length limit | chunk documents |
# | `needs-reasoning` | relevance needs inference, not similarity | cross-encoder reranker or an LLM stage |
# | `label-gap` | the returned document is *also* relevant but not judged | not a system error: improve the labels |
# | `ambiguous` | the query is underspecified | clarify upstream |
#
# Then count the tags. The most frequent one is your next project.

# %%
tags = {
    # fails[0]: "vocab",
    # fails[1]: "entity/number",
}
print(pd.Series(tags).value_counts() if tags else "Add your tags above, then re-run.")

# %% [markdown]
# ### The unjudged-document trap
# Benchmarks only contain judgments for documents that annotators happened to see. A retrieved document without a judgment is counted as **irrelevant**, even when it is a perfectly good answer. This punishes better, more diverse systems and is why `label-gap` exists as a tag. Always spot-check "false negatives" among the top results, especially when a new system disagrees with the pool the labels came from.
#
# ## 6. Behavioural tests: the quirks no average shows you
# Embedding models have characteristic blind spots. Probe them explicitly with **triplets**: an *anchor*, a *positive* that should be closer and a *negative* that should be farther. A model passes a triplet if `sim(anchor, positive) > sim(anchor, negative)`.
#
# Several of these are *designed to be hard*. Passing rates tell you what to expect and where a reranker or rules are needed.

# %%
behaviour_tests = [
    # (category, anchor, should-be-close positive, should-be-farther negative)
    ("paraphrase", "How do I reset my password?", "I forgot my password, how can I change it?", "How do I reset my router?"),
    ("typo", "The weather is nice today", "The wether is nise todya", "The stock market closed lower today"),
    ("case/format", "Please CANCEL my subscription", "please cancel my subscription", "Please renew my subscription"),
    ("negation", "The drug is effective for children", "The medication works well in kids", "The drug is not effective for children"),
    ("negation", "She likes living in Berlin", "She enjoys life in Berlin", "She does not like living in Berlin"),
    ("number", "The dose is 5 mg per day", "Take five milligrams daily", "The dose is 500 mg per day"),
    ("entity swap", "Alice sent money to Bob", "Bob received money from Alice", "Bob sent money to Alice"),
    ("antonym", "The new policy increased unemployment", "Joblessness went up after the policy change", "The new policy decreased unemployment"),
    ("cross-language", "The dog is running in the park", "Der Hund läuft im Park", "Die Katze schläft auf dem Sofa"),
    ("abbreviation", "The EU raised interest rates", "The European Union increased interest rates", "The EU raised import tariffs"),
]


def run_behaviour_tests(model_name, tests, q_prompt=None):
    m = SentenceTransformer(model_name, device=DEVICE)
    out = []
    for cat, a, p, n in tests:
        ea = m.encode([a], prompt=q_prompt, normalize_embeddings=True)[0]
        ep, en = m.encode([p, n], normalize_embeddings=True)
        out.append({"category": cat, "margin": float(ea @ ep - ea @ en), "anchor": a})
    df = pd.DataFrame(out)
    df["pass"] = df["margin"] > 0
    return df


report = {name: run_behaviour_tests(mn, behaviour_tests) for name, mn in
          [("MiniLM", "sentence-transformers/all-MiniLM-L6-v2"), ("BGE-small", "BAAI/bge-small-en-v1.5")]}
summary = pd.DataFrame({name: df.groupby("category")["margin"].mean().round(3) for name, df in report.items()})
summary["MiniLM pass"] = report["MiniLM"].groupby("category")["pass"].mean().values
summary["BGE pass"] = report["BGE-small"].groupby("category")["pass"].mean().values
display(summary)
print({name: f"{df['pass'].mean():.0%}" for name, df in report.items()}, "overall pass rate")

# %% [markdown]
# **Read it.** Positive margin = pass; the margin's size shows how confident. Negation, number and entity-swap tests are classic failure modes: a bi-encoder compresses a sentence into a topic-like vector, and "good" vs "not good" differ in few tokens. Know this before you use embeddings for tasks where such distinctions are the whole point (legal, medical, financial text), and add a reranker or rule layer.
#
# ### Exercise 7.4: your own behavioural suite
# Add at least 5 triplets from the domain you actually care about (jargon, abbreviations, units, German/English mixes). Re-run. A suite like this is cheap to keep and catches regressions when you change models.

# %%
my_tests = [
    # ("domain", "anchor", "positive", "negative"),
]
if my_tests:
    display(run_behaviour_tests("BAAI/bge-small-en-v1.5", my_tests))

# %% [markdown]
# ## 7. Cross-checking with the library's evaluator, and MTEB
# Your own metric code is valuable, but verify it once against a trusted implementation. Sentence Transformers ships `InformationRetrievalEvaluator`. We compare on a subset of the benchmark (to avoid re-encoding everything).

# %%
try:
    from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator        # current location
except ImportError:
    from sentence_transformers.evaluation import InformationRetrievalEvaluator                             # older versions
from emb_utils import make_subset

s_corpus, s_queries, s_qrels = make_subset(corpus, queries, qrels, n_queries=50, n_distractors=500, seed=1)
evaluator = InformationRetrievalEvaluator(
    queries=s_queries, corpus=s_corpus, relevant_docs={q: set(r) for q, r in s_qrels.items()},
    ndcg_at_k=[10], mrr_at_k=[10], accuracy_at_k=[10], name="scifact-subset", show_progress_bar=False, write_csv=False)

ev_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEVICE)
lib = evaluator(ev_model)
print({k: round(float(v), 4) for k, v in lib.items() if "ndcg@10" in k or "mrr@10" in k})

# our own code on the same subset
sub_ids, sub_qids = list(s_corpus), list(s_queries)
E_sub_d = ev_model.encode([s_corpus[d] for d in sub_ids], normalize_embeddings=True, batch_size=32)
E_sub_q = ev_model.encode([s_queries[q] for q in sub_qids], normalize_embeddings=True, batch_size=32)
idx, _ = topk_cosine(E_sub_q, E_sub_d, k=10)
mine, _ = evaluate_rankings({q: [sub_ids[j] for j in idx[i]] for i, q in enumerate(sub_qids)}, s_qrels, ks=(10,))
print("our implementation:", {"ndcg@10": round(mine["ndcg@10"], 4), "mrr@10": round(mine["mrr@10"], 4)})

# %% [markdown]
# The two should agree closely (tiny differences are possible from tie-breaking and from how each handles ids). If they disagree by more than a hair, one of the pipelines has a bug: usually a mismatch in ids, normalisation, or which documents are in the corpus.
#
# ### MTEB: the standard benchmark harness
# `mteb` runs many standard datasets for you and produces numbers comparable with the public leaderboard. Its quickstart (checked December 2026):
#
# ```bash
# pip install mteb
# ```
# ```python
# import mteb
# model = mteb.get_model("sentence-transformers/all-MiniLM-L6-v2")      # falls back to SentenceTransformer(name) if MTEB has no special wrapper
# tasks = mteb.get_tasks(tasks=["SciFact"])                               # pick tasks relevant to you; the full suite takes hours
# results = mteb.evaluate(model, tasks=tasks)
# ```
# Use it to (a) compare with published numbers, (b) test your *own* fine-tuned model on standard tasks to check you did not damage general ability. For decisions about your application, your own golden set matters more than any public average.

# %% [markdown]
# ## 8. Choosing a similarity threshold
# Many applications need a cut-off: "treat as duplicate above 0.9", "show a result only if similarity is at least 0.5". Cosine values are **not comparable across models** (notebook 01), so calibrate with labelled data. Use **precision-recall** over a threshold sweep:
# - positives: (query, relevant document) pairs,
# - negatives: (query, top-ranked *non*-relevant document): hard negatives, as in real use.

# %%
Q, D = EMB["bge"]
doc_index = {d: i for i, d in enumerate(doc_ids)}
scores, y = [], []
for i, q in enumerate(query_ids):
    for d in qrels[q]:
        scores.append(float(Q[i] @ D[doc_index[d]]))
        y.append(1)
    hard = next(d for d in systems["BGE-small"][q] if d not in qrels[q])
    scores.append(float(Q[i] @ D[doc_index[hard]]))
    y.append(0)
scores, y = np.array(scores), np.array(y)

from sklearn.metrics import precision_recall_curve

prec, rec, thr = precision_recall_curve(y, scores)
f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
best_i = int(np.argmax(f1[:-1]))
print(f"best-F1 threshold = {thr[best_i]:.3f} (precision {prec[best_i]:.2f}, recall {rec[best_i]:.2f})")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
axes[0].hist(scores[y == 1], bins=25, alpha=0.6, label="relevant pairs")
axes[0].hist(scores[y == 0], bins=25, alpha=0.6, label="hard non-relevant pairs")
axes[0].axvline(thr[best_i], color="k", ls="--")
axes[0].set_xlabel("cosine similarity")
axes[0].legend()
axes[1].plot(rec, prec)
axes[1].set_xlabel("recall")
axes[1].set_ylabel("precision")
plt.tight_layout()
plt.show()

# %% [markdown]
# The overlap between the two histograms is the honest picture: no threshold separates them perfectly. Choose the operating point from the *cost of each error* (a missed duplicate vs a false alarm), not by maximising F1 by default.
#
# ## 9. Evaluation as a habit: log every experiment
# Keep a small, append-only log of runs with their configuration and metrics. It prevents the "which setting gave that good number?" archaeology that wastes weeks.

# %%
RUNS = Path("cache/runs.jsonl")


def log_run(name, config, metrics):
    RUNS.parent.mkdir(exist_ok=True)
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "name": name, "config": config, "metrics": {k: round(float(v), 4) for k, v in metrics.items()}}
    with RUNS.open("a") as f:
        f.write(json.dumps(rec) + "\n")


for name, means in results.items():
    log_run(name, {"dataset": "scifact-test", "n_queries": len(query_ids), "n_docs": len(doc_ids)}, means)
pd.DataFrame([{**{"name": r["name"]}, **r["metrics"]} for r in map(json.loads, RUNS.read_text().splitlines())]).tail(6)

# %% [markdown]
# **Regression guard.** In a project with CI, turn the golden set into a test: fail the build if `ndcg@10` drops more than your noise margin below the stored baseline.
#
# ```python
# BASELINE = 0.70
# NOISE = 0.02          # from your bootstrap CI
# assert current_ndcg >= BASELINE - NOISE, f"retrieval regressed: {current_ndcg:.3f}"
# ```
#
# ### In practice
# - Evaluate **retrieval and generation separately** in RAG. Retrieval recall@k is the ceiling of everything after it.
# - LLM-as-judge relevance labelling scales annotation, but calibrate it: compare its labels with human labels on a sample and report the agreement before trusting it.
# - **Online metrics win** eventually (click-through, task completion, reformulation rate), but offline sets let you iterate in minutes instead of weeks.
# - Re-run evaluation when **data changes** (new document types), not only when the model changes.
# - Beware leakage: if your documents or queries appeared in a model's training data, scores are optimistic. Public benchmarks are especially exposed; your private golden set is not.

# %% [markdown]
# ## Summary
# - Evaluate on a golden set from your domain; separate development and test.
# - Use recall@k for candidate generation, nDCG and MRR for ranking quality, and always report uncertainty.
# - Paired tests and sign tests tell you whether a difference is real; subsampling tells you how many queries you need.
# - Read failures; tag them; fix the most frequent cause.
# - Behavioural triplets expose known weaknesses; thresholds need calibration per model.
# - Log everything.
#
# **Next:** notebook 08 changes the model itself to improve those numbers.

# %% [markdown]
# ## Solutions
#
# **7.1**
# ```python
# def precision_at_k(ranked, relevant, k):
#     return sum(d in relevant for d in ranked[:k]) / k
#
# def average_precision(ranked, relevant, k=None):
#     cutoff = ranked[:k] if k else ranked
#     hits, total = 0, 0.0
#     for r, d in enumerate(cutoff, start=1):
#         if d in relevant:
#             hits += 1
#             total += hits / r
#     denom = min(k, len(relevant)) if k else len(relevant)
#     return total / denom if denom else 0.0
# ```
#
# **7.2**
# ```python
# def win_loss_tie(a_vals, b_vals, tol=1e-9):
#     d = np.asarray(a_vals, float) - np.asarray(b_vals, float)
#     return int((d > tol).sum()), int((d < -tol).sum()), int((np.abs(d) <= tol).sum())
# ```
