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
# # 09 · Capstone: semantic search over your own documents
# **Time: about 2 hours.** Everything from notebooks 00 to 08 in one working system:
#
# ```
# files ──▶ load ──▶ chunk ──▶ (header + chunk) ──▶ embed ──▶ store + manifest
#                                                               │
# query ──▶ [dense]  ─┐                                         ▼
#           [BM25]   ─┴─▶ RRF ──▶ (filter) ──▶ (cross-encoder rerank) ──▶ results
#                                                               │
#                                          your own eval set ◀──┘ (measure every change)
# ```
#
# **Contents**
# 1. Decisions to make before writing code
# 2. Load documents
# 3. Chunking (and why it matters more than the model)
# 4. Embedding with context headers
# 5. Storing with a manifest, and incremental updates
# 6. Retrieval: dense, BM25, hybrid, rerank, filters
# 7. Your own evaluation set, and experiments that use it
# 8. A small UI (optional)
# 9. The production checklist
#
# **What it searches.** Put your own notes, papers or text files into a folder called `my_docs/` next to this notebook (supported: `.md`, `.txt`, `.ipynb` markdown cells, and `.pdf` if `pypdf` is installed). If that folder does not exist, the notebook searches **this tutorial's own notebooks**, so it works out of the box and you can ask it questions about what you just learnt.

# %% [markdown]
# ## 1. Decisions to make before writing code
# Professionals write these down first, because they determine every later choice.
#
# | Question | Why it matters | Choice in this notebook |
# |---|---|---|
# | How many chunks? | picks the index type | thousands: exact search, no ANN needed |
# | How often does the data change? | batch rebuild or incremental updates | incremental, by content hash (section 5) |
# | What do queries look like? | keywords vs natural language decides hybrid vs dense | both; measured in section 7 |
# | Which languages? | model choice | English default; swap in `bge-m3` or a multilingual model for mixed German and English |
# | Privacy: may text leave your machine? | local model vs API | local models only |
# | Who may see which documents? | filters must run **before** ranking | path-prefix filter demo (section 6) |
# | Latency and cost budget? | rerank or not; model size | small models; rerank optional |
# | How will you know it works? | needs a labelled set | write one yourself (section 7) |

# %%
import hashlib
import json
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from emb_utils import embed_cached, get_device, mrr_at_k, set_seed

set_seed(42)
DEVICE = get_device()

MODEL_NAME = "BAAI/bge-small-en-v1.5"                                   # 33M parameters, 384 dims, 512-token limit
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # the model card's query instruction; documents get none
MAX_TOKENS, OVERLAP = 200, 30                                           # chunk size in model tokens, and overlap between neighbouring chunks
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
DOCS_DIR = Path("my_docs")
if not DOCS_DIR.exists() or not any(DOCS_DIR.rglob("*.*")):
    print(f"'{DOCS_DIR}' not found or empty: searching this tutorial's own notebooks and notes instead.")
    DOCS_DIR, USING_FALLBACK = Path("."), True
else:
    USING_FALLBACK = False
print("searching:", DOCS_DIR.resolve())

# %% [markdown]
# ## 2. Load documents
# A loader should return, for every document: a stable **id** (the relative path), the **text**, and any **metadata** you will want later (title, path, modified time). Garbage in, garbage out: spend ten minutes looking at what the loader produces.

# %%
SUPPORTED = {".md", ".txt", ".ipynb", ".pdf"}
SKIP_DIRS = {"cache", "__pycache__", ".ipynb_checkpoints", ".git", "node_modules", ".venv", "venv"}


def read_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".md", ".txt"):
        return path.read_text(encoding="utf-8", errors="ignore")
    if ext == ".ipynb":
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        join = lambda src: "".join(src) if isinstance(src, list) else src
        return "\n\n".join(join(c["source"]) for c in cells if c["cell_type"] == "markdown")      # prose only, not code
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            print(f"  (skipping {path.name}: pip install pypdf to read PDFs)")
            return ""
        return "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    return ""


def load_documents(folder: Path):
    docs = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in SUPPORTED or any(part in SKIP_DIRS or part.startswith(".") and part not in (".", "..") for part in path.relative_to(folder).parts[:-1]):
            continue
        text = read_file(path).strip()
        if len(text) < 50:
            continue
        docs.append({"doc_id": str(path.relative_to(folder)), "title": path.stem, "text": text,
                     "hash": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]})
    return docs


docs = load_documents(DOCS_DIR)
print(f"{len(docs)} documents, {sum(len(d['text']) for d in docs):,} characters")
pd.DataFrame([{"doc_id": d["doc_id"], "chars": len(d["text"]), "hash": d["hash"]} for d in docs]).head(12)

# %% [markdown]
# ## 3. Chunking
# A model embeds a *whole text* into one vector. If the text is a 30-page document, that vector is a blurry average, and the model's length limit may silently cut most of it away (notebook 03). **Chunking** splits documents into passages that each carry one idea.
#
# | Parameter | Too small | Too large |
# |---|---|---|
# | chunk size | loses context ("it", "the above"); many near-meaningless chunks | blurry vectors; irrelevant text diluting the match; truncation |
# | overlap | gaps: an answer split across the boundary is lost | duplicate hits, bigger index |
#
# Common practical starting points: a few hundred tokens, with overlap of roughly 10 to 20%. Treat them as defaults to *measure* (section 7), not as truths.
#
# | Strategy | Idea | Use when |
# |---|---|---|
# | **fixed token windows** | slide a window of N tokens | unstructured text; simplest baseline |
# | **structure-aware** | split at headings and paragraphs, pack up to a limit | Markdown, HTML, papers, documentation |
# | **semantic** | start a new chunk where adjacent-sentence similarity drops | long, flowing prose; costs an embedding pass |
# | **parent-child** | retrieve small chunks, return their larger parent | when small chunks match well but the answer needs context |
# | **contextual headers** | prepend title and heading path to each chunk's embedded text | almost always cheap and helpful (section 4) |
#
# ### Exercise 9.1: fixed token windows
# Implement `chunk_by_tokens(text, tokenizer, max_tokens, overlap)`. Use the tokenizer's **offset mapping** (`return_offsets_mapping=True`, needs a fast tokenizer) to cut the *original* string, so chunks are exact substrings and not decoded approximations. Consecutive windows start `max_tokens - overlap` tokens apart; stop after the window that reaches the end.

# %%
def chunk_by_tokens(text, tokenizer, max_tokens=200, overlap=30):
    ...


# %%
# Check cell
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(MODEL_NAME, device=DEVICE)
tok = model.tokenizer
demo = "word " * 100
pieces = chunk_by_tokens(demo, tok, max_tokens=30, overlap=10)
n_tok = lambda t: len(tok(t, add_special_tokens=False, verbose=False)["input_ids"])
assert len(pieces) >= 4 and all(n_tok(p) <= 30 for p in pieces), "windows too long or too few"
assert pieces[0].startswith("word") and pieces[-1].rstrip().endswith("word")
assert all(p in demo for p in pieces), "chunks must be exact substrings"
assert chunk_by_tokens("short text", tok, 30, 10) == ["short text"]
print(f"chunk_by_tokens works: {len(pieces)} windows of up to 30 tokens")


# %% [markdown]
# ### Structure-aware chunking
# Given. It splits Markdown at headings (ignoring `#` lines inside code fences), remembers the heading path, merges very short sections into the next one, and falls back to token windows for sections that are too long. Read it.

# %%
def chunk_markdown(text, tokenizer, max_tokens=200, overlap=30, min_tokens=40):
    sections, path, buf, in_fence = [], [], [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if buf:
                sections.append((" > ".join(path), "\n".join(buf).strip()))
                buf = []
            level = len(m.group(1))
            path = path[:level - 1] + [m.group(2).strip()]
        else:
            buf.append(line)
    if buf:
        sections.append((" > ".join(path), "\n".join(buf).strip()))

    count = lambda t: len(tokenizer(t, add_special_tokens=False, verbose=False)["input_ids"])
    chunks, pending = [], ""
    for heading, body in sections:
        body = (pending + "\n" + body).strip() if pending else body
        pending = ""
        if not body:
            continue
        if count(body) < min_tokens:                  # too short to stand alone: carry into the next section
            pending = (heading + "\n" + body).strip() if heading else body
            continue
        for piece in (chunk_by_tokens(body, tokenizer, max_tokens, overlap) if count(body) > max_tokens else [body]):
            chunks.append({"heading": heading, "text": piece})
    if pending:
        chunks.append({"heading": "", "text": pending})
    return chunks


def build_chunks(docs, tokenizer, max_tokens=MAX_TOKENS, overlap=OVERLAP):
    out = []
    for d in docs:
        for j, c in enumerate(chunk_markdown(d["text"], tokenizer, max_tokens, overlap)):
            out.append({"chunk_id": f'{d["doc_id"]}#{j}', "doc_id": d["doc_id"], "title": d["title"], "heading": c["heading"], "text": c["text"]})
    return out


chunks = build_chunks(docs, tok)
lengths = [n_tok(c["text"]) for c in chunks]
print(f"{len(chunks)} chunks | tokens per chunk: median {int(np.median(lengths))}, max {max(lengths)}")
plt.hist(lengths, bins=30)
plt.xlabel("tokens per chunk")
plt.ylabel("count")
plt.show()
for c in chunks[3:5]:
    print(f"\n[{c['chunk_id']}] heading: {c['heading']!r}\n{c['text'][:300]}...")

# %% [markdown]
# **Look at the chunks.** Do they stand on their own? Are boundaries sensible? Are there stray artefacts (page numbers, navigation text, repeated headers)? Fixing loader and chunker problems is usually worth more than a better model.
#
# ## 4. Embedding with context headers
# A chunk that says "It was introduced in 2017" is useless without knowing what "it" is. A cheap, effective fix: embed `title | heading path` *plus* the chunk text. (A heavier variant, described in Anthropic's *Contextual Retrieval* write-up, has a language model write a one- or two-sentence context for each chunk; see REFERENCES.) The displayed result still shows the original text.
#
# Documents get no prompt; queries get the model's query instruction. Normalise, so cosine equals dot product.

# %%
def embed_text(c, header=True):
    return f"{c['title']} | {c['heading']}\n{c['text']}" if header else c["text"]


def embed_chunks(chunks, header=True, label="cap"):
    return embed_cached(model, [embed_text(c, header) for c in chunks], f"{label}-{'h' if header else 'n'}", model_id=MODEL_NAME,
                        normalize_embeddings=True, batch_size=32, show_progress_bar=True)


t0 = time.time()
E = embed_chunks(chunks, header=True)
print(f"{E.shape} embedded in {time.time() - t0:.0f}s (cached afterwards)")

# %% [markdown]
# ## 5. Storing with a manifest, and incremental updates
# Vectors without a record of how they were made are a trap: months later, nobody knows which model, prompt, or chunk size produced them, and mixing vectors from two models gives nonsense with no error message. Store a **manifest** beside the vectors, and **refuse to load** an index that does not match the configuration you are about to query it with.
#
# ### Exercise 9.2: manifest check
# Write `check_manifest(manifest, expected)` which raises `ValueError` listing every key in `expected` whose value differs in `manifest` (or is missing). Return `None` when all match.

# %%
def check_manifest(manifest, expected):
    ...


# %%
# Check cell
assert check_manifest({"model": "m", "dim": 3}, {"model": "m"}) is None
try:
    check_manifest({"model": "a", "dim": 3}, {"model": "b", "dim": 3, "prompt": "x"})
    raise AssertionError("should have raised")
except ValueError as e:
    assert "model" in str(e) and "prompt" in str(e) and "dim" not in str(e)
print("check_manifest works.")

# %%
import sentence_transformers

INDEX_DIR = Path("cache/capstone_index")


def save_index(chunks, E, docs, path=INDEX_DIR):
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "vectors.npy", E.astype("float32"))
    (path / "chunks.jsonl").write_text("\n".join(json.dumps(c) for c in chunks), encoding="utf-8")
    manifest = {
        "model": MODEL_NAME, "dim": int(E.shape[1]), "normalised": True, "query_prefix": QUERY_PREFIX, "doc_header": "title | heading",
        "chunking": {"max_tokens": MAX_TOKENS, "overlap": OVERLAP, "splitter": "markdown+tokens"},
        "n_chunks": len(chunks), "docs": {d["doc_id"]: d["hash"] for d in docs},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "versions": {"sentence_transformers": sentence_transformers.__version__},
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_index(path=INDEX_DIR, expected=None):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    check_manifest(manifest, expected or {})
    chunks = [json.loads(line) for line in (path / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    return chunks, np.load(path / "vectors.npy"), manifest


manifest = save_index(chunks, E, docs)
chunks2, E2, manifest2 = load_index(expected={"model": MODEL_NAME, "dim": 384 if "bge-small" in MODEL_NAME else manifest["dim"], "normalised": True})
print("round trip ok:", np.allclose(E, E2), "|", manifest2["n_chunks"], "chunks | model", manifest2["model"])

# %% [markdown]
# ### Incremental updates
# Re-embedding everything after each edit does not scale. Keep a **content hash per document** in the manifest. On each run, compare the hashes with the files on disk and embed only what changed. (If the **model, prompt, or chunking** changes, everything is stale: rebuild.)
#
# ### Exercise 9.3: plan the update
# Write `plan_update(old, new)` where `old` and `new` map `doc_id -> hash`. Return four sorted lists: `added`, `changed`, `removed`, `unchanged`.

# %%
def plan_update(old, new):
    ...


# %%
# Check cell
a, c, r, u = plan_update({"a": "1", "b": "2", "c": "3"}, {"b": "2", "c": "9", "d": "4"})
assert (a, c, r, u) == (["d"], ["c"], ["a"], ["b"]), (a, c, r, u)
print("plan_update works.")
added, changed, removed, unchanged = plan_update(manifest["docs"], {d["doc_id"]: d["hash"] for d in docs})
print(f"since the index was saved: {len(added)} added, {len(changed)} changed, {len(removed)} removed, {len(unchanged)} unchanged")

# %% [markdown]
# ## 6. Retrieval: dense, BM25, hybrid, rerank, filters
# One class wraps the stages from notebooks 06 and 07 so that each can be switched on or off and measured separately.
#
# | Mode | What | Strength | Weakness |
# |---|---|---|---|
# | `dense` | cosine similarity of embeddings | paraphrases, concepts | rare names, codes, exact terms |
# | `bm25` | lexical match | exact terms, identifiers | vocabulary mismatch |
# | `hybrid` | both, fused by reciprocal rank fusion (RRF) | robust default | two systems to maintain |
# | `+ rerank` | a cross-encoder rescores the top candidates | accuracy | latency per query |
#
# **Filters run before ranking.** If you rank first and filter after, a selective filter can leave you with fewer than `k` results (notebook 06), and for access control the order is also a *security* matter: restricted text must never enter the candidate list. Below, a path prefix defines the allowed set, and scores outside it are set to $-\infty$.

# %%
from rank_bm25 import BM25Okapi

tokenise = lambda t: re.findall(r"\w+", t.lower())


def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            scores[i] = scores.get(i, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self, chunks, E, model, query_prefix, header=True, reranker=None):
        self.chunks, self.E, self.model, self.query_prefix, self.reranker = chunks, E, model, query_prefix, reranker
        self.bm25 = BM25Okapi([tokenise(embed_text(c, header)) for c in chunks], k1=1.5, b=0.75)
        self.paths = np.array([c["doc_id"] for c in chunks])

    def _mask(self, path_prefix):
        return np.ones(len(self.chunks), bool) if not path_prefix else np.array([p.startswith(path_prefix) for p in self.paths])

    @staticmethod
    def _top(scores, mask, k):
        s = np.where(mask, scores, -np.inf)
        idx = np.argpartition(-s, min(k, len(s) - 1))[:k]
        idx = idx[np.argsort(-s[idx])]
        return [int(i) for i in idx if np.isfinite(s[i])]

    def search(self, query, k=5, mode="hybrid", rerank=False, path_prefix=None, n_candidates=30):
        mask = self._mask(path_prefix)
        pool = n_candidates if (rerank and self.reranker is not None) else k
        pool = max(pool, k)
        dense_rank = bm25_rank = None
        if mode in ("dense", "hybrid"):
            q = self.model.encode([query], prompt=self.query_prefix, normalize_embeddings=True)[0]
            dense_rank = self._top(self.E @ q, mask, max(pool, 50) if mode == "hybrid" else pool)
        if mode in ("bm25", "hybrid"):
            bm25_rank = self._top(np.asarray(self.bm25.get_scores(tokenise(query))), mask, max(pool, 50) if mode == "hybrid" else pool)
        ranked = {"dense": dense_rank, "bm25": bm25_rank, "hybrid": rrf([dense_rank, bm25_rank]) if mode == "hybrid" else None}[mode][:pool]
        if rerank and self.reranker is not None and ranked:
            scores = self.reranker.predict([(query, embed_text(self.chunks[i], True)) for i in ranked], show_progress_bar=False)
            ranked = [ranked[j] for j in np.argsort(-np.asarray(scores))]
        return ranked[:k]

    def show(self, query, **kw):
        for rank, i in enumerate(self.search(query, **kw), start=1):
            c = self.chunks[i]
            print(f"{rank}. [{c['doc_id']}] {c['heading'][:70]}\n   {c['text'][:200].replace(chr(10), ' ')}...")


from sentence_transformers import CrossEncoder

try:
    reranker = CrossEncoder(RERANK_MODEL, device=DEVICE)
except Exception as e:                                       # offline or blocked: keep going without reranking
    print("reranker unavailable:", type(e).__name__)
    reranker = None
retriever = Retriever(chunks, E, model, QUERY_PREFIX, header=True, reranker=reranker)

# %%
question = "why does a bigger batch help contrastive training" if USING_FALLBACK else input("Ask something about your documents: ")
print("QUESTION:", question, "\n")
for mode, rr in [("dense", False), ("hybrid", False), ("hybrid", True)]:
    print(f"--- {mode}{' + rerank' if rr else ''} ---")
    retriever.show(question, k=3, mode=mode, rerank=rr)

# %%
# Filter demo: only search inside one sub-path (access control or scoping).
some_path = docs[0]["doc_id"]
hits = retriever.search(question, k=5, mode="hybrid", path_prefix=some_path)
print(f"restricted to '{some_path}':", sorted({chunks[i]['doc_id'] for i in hits}))
assert all(chunks[i]["doc_id"].startswith(some_path) for i in hits)

# %% [markdown]
# ### When would you need FAISS?
# The retriever above does exact search with one matrix product. That is the right answer for thousands to (roughly) hundreds of thousands of chunks on a normal machine. Beyond that, use an index from notebook 06. The code is the same shape; here is the exact index as a drop-in check.

# %%
import faiss

index = faiss.IndexFlatIP(E.shape[1])
index.add(E.astype("float32"))
q = model.encode([question], prompt=QUERY_PREFIX, normalize_embeddings=True).astype("float32")
D_, I_ = index.search(q, 5)
mine = retriever.search(question, k=5, mode="dense")
print("FAISS flat top-5 == numpy top-5:", list(I_[0]) == mine)

# %% [markdown]
# ## 7. Your own evaluation set, and experiments that use it
# Without a labelled set, every change is a guess. You need only a few dozen questions. A lightweight labelling scheme that needs no tooling: for each question, write a **substring that any correct passage must contain** (a name, a number, a distinctive phrase). A chunk is judged relevant if it contains that string (case-insensitive). It is crude (it misses correct paraphrases) but cheap, consistent, and good enough to *compare configurations*, which is what we need.
#
# **Writing good questions:** use the words a *user* would use, not the words of the document; vary the type (factual, how-to, concept, identifier lookup); include some where only a keyword match can win (a code, a name) and some where only meaning can (paraphrase).
#
# For the built-in fallback corpus, a starter set is provided. **Replace `EVAL` with questions about your own documents** when you use `my_docs/`.

# %%
EVAL = [
    # (question as a user would ask it, substring a relevant passage must contain)
    ("Why do bigger batches usually give better contrastive training?", "free negatives"),
    ("How can I compress embeddings to single bits?", "ubinary"),
    ("Which parameter trades off recall and speed in an IVF index?", "nprobe"),
    ("What happens to general ability after domain fine-tuning?", "forgetting"),
    ("Which documents get counted as wrong although they are good answers?", "unjudged"),
    ("Why are some vectors nearest neighbours of everything?", "hubness"),
    ("How do I get a sentence vector from token vectors?", "pooling"),
    ("How do I combine keyword and vector search results?", "reciprocal rank fusion"),
] if USING_FALLBACK else []        # <- write your own pairs here when you use my_docs/

if not EVAL:
    print("Add (question, must-contain substring) pairs to EVAL to run the experiments below.")


# %%
def build_eval(chunks, eval_pairs):
    items = []
    for question, needle in eval_pairs:
        rel = {i: 1 for i, c in enumerate(chunks) if needle.lower() in (c["text"] + " " + c["heading"]).lower()}
        if rel:
            items.append((question, rel))
        else:
            print(f"  skipped (no chunk contains {needle!r}): {question}")
    return items


def run_eval(retriever, items, mode="hybrid", rerank=False, k=10):
    hits, mrrs = [], []
    for question, rel in items:
        ranked = retriever.search(question, k=k, mode=mode, rerank=rerank)
        hits.append(float(any(i in rel for i in ranked[:5])))
        mrrs.append(mrr_at_k(ranked, rel, k))
    return {"success@5": np.mean(hits), f"mrr@{k}": np.mean(mrrs)}


items = build_eval(chunks, EVAL)
if items:
    rows = {}
    for mode in ("bm25", "dense", "hybrid"):
        rows[mode] = run_eval(retriever, items, mode)
    if reranker is not None:
        rows["hybrid + rerank"] = run_eval(retriever, items, "hybrid", rerank=True)
    display(pd.DataFrame(rows).T.round(3))
    print(f"({len(items)} questions: with so few, differences below about 0.1 are noise; see notebook 07)")

# %% [markdown]
# ### Experiment A: does chunk size matter?
# Rebuild the chunks and vectors at several sizes and re-run the same evaluation. Relevance is defined by the substring, so the comparison across chunkings is consistent (a larger chunk contains the needle more often, which makes the question *easier*: keep this in mind and prefer judging **MRR** and **success@5** together with the output you see in the examples).

# %%
if items:
    rows = {}
    for size, ov in [(64, 10), (128, 20), (200, 30), (400, 60)]:
        ch = build_chunks(docs, tok, max_tokens=size, overlap=ov)
        Ev = embed_cached(model, [embed_text(c, True) for c in ch], f"cap-size{size}", model_id=MODEL_NAME, normalize_embeddings=True, batch_size=32)
        r = Retriever(ch, Ev, model, QUERY_PREFIX, header=True)
        it = build_eval(ch, EVAL)
        rows[f"{size} tokens (overlap {ov}), {len(ch)} chunks"] = run_eval(r, it, "hybrid")
    display(pd.DataFrame(rows).T.round(3))

# %% [markdown]
# ### Experiment B: do context headers help?
# Same chunks, vectors built with and without the `title | heading` prefix.

# %%
if items:
    rows = {}
    for header in (False, True):
        Eh = embed_chunks(chunks, header=header)
        r = Retriever(chunks, Eh, model, QUERY_PREFIX, header=header)
        rows[f"header={header}"] = {**{f"dense {k}": v for k, v in run_eval(r, items, "dense").items()}, **{f"hybrid {k}": v for k, v in run_eval(r, items, "hybrid").items()}}
    display(pd.DataFrame(rows).T.round(3))

# %% [markdown]
# ### Exercise 9.4: improve it, and prove it
# Pick **one** change and test it with the set above (and your own questions):
# - another model from notebook 04's shortlist (remember its prompts, dimension and length limit);
# - parent-child retrieval (embed small chunks, return the surrounding section);
# - a different RRF `k`, or weighted fusion instead of RRF;
# - query expansion: add a few synonyms or an LLM-written paraphrase to the query;
# - more `n_candidates` for the reranker.
#
# Report the metric before and after, and read at least five failures (notebook 07, section 5). A change that does not move the numbers beyond the noise is not an improvement.

# %% [markdown]
# ## 8. A small UI (optional)
# People use search tools that feel good. A minimal Gradio interface. Set `LAUNCH_UI = True` to start it; stop it by interrupting the cell. (`pip install gradio` first.)

# %%
LAUNCH_UI = False


def search_ui(query, mode, rerank, k):
    if not query.strip():
        return "Type a question."
    out = []
    for rank, i in enumerate(retriever.search(query, k=int(k), mode=mode, rerank=bool(rerank)), start=1):
        c = chunks[i]
        out.append(f"**{rank}. {c['doc_id']}**  \n*{c['heading']}*\n\n{c['text'][:500]}...\n\n---")
    return "\n\n".join(out) or "No results."


if LAUNCH_UI:
    import gradio as gr

    gr.Interface(fn=search_ui, inputs=[gr.Textbox(label="Question"), gr.Radio(["hybrid", "dense", "bm25"], value="hybrid", label="Mode"),
                                      gr.Checkbox(label="Rerank"), gr.Slider(1, 10, value=5, step=1, label="Results")],
                 outputs=gr.Markdown(), title="Semantic search").launch()
else:
    print("UI not started (set LAUNCH_UI = True). Preview:\n")
    print(search_ui(question, "hybrid", False, 2)[:600])

# %% [markdown]
# ## 9. The production checklist
# Every item below has bitten a real team. Use it as a review list before anything leaves your laptop.
#
# **Data and chunks**
# - [ ] Loader output inspected by eye on a sample; boilerplate (headers, footers, cookie banners) stripped.
# - [ ] Duplicates and near-duplicates removed (they eat result slots and distort statistics).
# - [ ] Chunk size and overlap chosen by measurement on your questions.
# - [ ] Every chunk carries metadata: source, title, section, date, access group.
#
# **Models and vectors**
# - [ ] Model, revision, prompts, max length, dimension and normalisation recorded in a manifest next to the vectors.
# - [ ] Index loading refuses on manifest mismatch (section 5).
# - [ ] Tested with **your** data: noisy text, other languages, very short and very long queries.
# - [ ] Truncation is not silently dropping text (notebook 03).
# - [ ] A plan for model upgrades: new model means re-embedding everything. Build the new index beside the old one, evaluate, then switch (blue/green), and keep the old one until you are sure.
#
# **Retrieval quality**
# - [ ] Hybrid baseline with BM25, not dense only.
# - [ ] Golden set of real questions, a metric you trust, and a regression test in CI with a noise margin (notebook 07).
# - [ ] Reranker considered, with its latency measured.
# - [ ] Failure analysis done by reading, not only by averages.
#
# **Operations**
# - [ ] Incremental updates by content hash; deletions propagate (deleted documents must disappear from the index, which matters for privacy law as well as for correctness).
# - [ ] **Access control as a pre-filter**, tested with an account that must *not* see certain documents.
# - [ ] Latency budget measured at the 95th percentile, not the mean; cold-start time of the model counted.
# - [ ] Cost: if using an API, tokens times price times re-embedding frequency; if local, memory (float32 vectors need `4 × dims × N` bytes) and the hardware.
# - [ ] Monitoring: log queries (with privacy in mind), zero-result and low-score rates, user feedback; review a sample weekly.
# - [ ] Drift: new document types or vocabulary appear over time; re-run the golden set when data changes, not only when code changes.
# - [ ] Backups of vectors *and* manifests; ability to rebuild from source.
# - [ ] Security: documents can contain instructions aimed at a downstream language model (prompt injection); treat retrieved text as data when you pass it on.
#
# **What professionals say again and again** (see REFERENCES for sources): measure first and build the evaluation before the fancy part; start with the simplest pipeline that could work; hybrid beats pure dense on many real corpora; chunking and data cleaning explain more failures than model choice; look at the data; and log everything so you can improve it later.

# %% [markdown]
# ## You have finished the day
# What you can now do, concretely:
# - explain what an embedding is, from TF-IDF vectors to transformer encoders;
# - train one from scratch (word2vec) and use pretrained ones with correct parameters, prompts, truncation and quantisation;
# - explore and diagnose embedding spaces;
# - search at scale, with hybrid retrieval and reranking;
# - evaluate honestly with confidence intervals and error analysis;
# - fine-tune, and know when not to;
# - assemble the whole thing into a system and review it against a production checklist.
#
# **Where to go next.** Pick an idea from the capstone's exercise 9.4 and take it as far as it goes; swap your own data into `my_docs/`; read the papers in REFERENCES that match the parts you found hardest; and compare your own model choice with the public leaderboard (notebook 07, MTEB section) only after your own golden set agrees.

# %% [markdown]
# ## Solutions
#
# **9.1**
# ```python
# def chunk_by_tokens(text, tokenizer, max_tokens=200, overlap=30):
#     enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
#     offsets = enc["offset_mapping"]
#     n = len(offsets)
#     if n <= max_tokens:
#         return [text.strip()] if text.strip() else []
#     step = max(1, max_tokens - overlap)
#     chunks, start = [], 0
#     while start < n:
#         end = min(start + max_tokens, n)
#         chunks.append(text[offsets[start][0]:offsets[end - 1][1]])
#         if end == n:
#             break
#         start += step
#     return chunks
# ```
#
# **9.2**
# ```python
# def check_manifest(manifest, expected):
#     bad = [f"{k}: index has {manifest.get(k, '<missing>')!r}, expected {v!r}" for k, v in expected.items() if manifest.get(k, object()) != v]
#     if bad:
#         raise ValueError("Index does not match the current configuration:\n  " + "\n  ".join(bad))
# ```
#
# **9.3**
# ```python
# def plan_update(old, new):
#     added = sorted(set(new) - set(old))
#     removed = sorted(set(old) - set(new))
#     both = set(old) & set(new)
#     changed = sorted(d for d in both if old[d] != new[d])
#     unchanged = sorted(d for d in both if old[d] == new[d])
#     return added, changed, removed, unchanged
# ```
