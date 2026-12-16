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
# # 00 · Setup and the map of the territory
# **Time: about 30 minutes.** You will leave this notebook with a working environment, a mental map of the whole embedding pipeline, and your first embeddings.
#
# ## What today looks like
#
# | Block | Notebook | You will be able to... | Time |
# |---|---|---|---|
# | Morning: **making** embeddings | 01 Vectors and geometry | explain what an embedding is, build sparse and dense ones by hand, pick a similarity metric | 60 min |
# | | 02 Word2vec | train static word embeddings from scratch and with gensim, and know what each hyperparameter does | 75 min |
# | | 03 Transformer encoders by hand | go from text to a sentence vector step by step (tokeniser, model, pooling, normalisation) | 75 min |
# | Midday: **using** existing embeddings | 04 Pretrained models in practice | choose a model, use prompts, truncate dimensions, quantise, call an API | 60 min |
# | | 05 Exploring embedding spaces | cluster, visualise, classify, and diagnose embeddings you did not train | 60 min |
# | | 06 Vector search | build exact and approximate indexes, tune them, add hybrid search and reranking | 60 min |
# | Afternoon: **like a professional** | 07 Evaluation | measure retrieval quality properly, with confidence intervals and error analysis | 60 min |
# | | 08 Fine-tuning | train an embedding model with a contrastive loss and prove it helped | 90 min |
# | | 09 Capstone | ship a semantic search engine over your own documents, with a production checklist | 120 min |
#
# That is about 11 hours of work plus breaks, more than a comfortable single day. The README has an hour-by-hour plan for one long day (notebooks 00 to 07) and a half-day follow-up (08 and 09), plus a compressed path if you really want all of it in one day.
#
# ## Conventions used in every notebook
# - **Exercise** cells contain `...` where you write code. The cell right after is a **Check** cell with assertions. Try before you peek at the solutions section at the bottom of that notebook.
# - **Parameters** tables explain each knob: what it does, a sensible default, and what breaks if you get it wrong.
# - **In practice** boxes say what professionals do differently from tutorials.
# - Cells that are slow or heavy are marked with a runtime estimate. Every expensive result is cached on disk (folder `cache/`), so a re-run is instant.
#
# ## Install
# Python 3.10 or newer. In a terminal, in the folder that holds `emb_utils.py`:
#
# ```bash
# python -m venv .venv
# source .venv/bin/activate          # Windows: .venv\Scripts\activate
# pip install -r requirements.txt
# ```
#
# Then open the notebooks in VS Code (Jupyter extension) or JupyterLab and select the `.venv` kernel.
#
# **Version note (checked December 2026).** Sentence Transformers is at v6.x, which needs `transformers` v5 and `torch` 2.2 or newer. All code here uses the stable top-level API (`SentenceTransformer`, `encode`, `similarity`, `SentenceTransformerTrainer`, `losses`), which is the same across v3 to v6, apart from small differences that I point out where they matter. If you hit an error that mentions a renamed argument, check the library's migration guide first (link in `REFERENCES.md`).

# %% [markdown]
# ## The map: what "making an embedding" actually involves
#
# An **embedding** is a function that maps an object (a word, a sentence, an image, a user, a product) to a fixed-length list of numbers, so that *geometry encodes meaning*: things that are similar in the way you care about end up close together.
#
# For text, a modern pipeline has these stages. Every later notebook zooms into one or two of them.
#
# ```
#   raw text
#      │  (1) clean + split into chunks            ← notebook 09 (chunking), 05
#      ▼
#   chunks of text
#      │  (2) tokenise: text → integer ids          ← notebook 03
#      ▼
#   token ids + attention mask
#      │  (3) encoder (transformer): ids → one vector per token   ← notebooks 02 (static), 03 (contextual)
#      ▼
#   token vectors  (batch × tokens × hidden)
#      │  (4) pooling: many token vectors → ONE vector   ← notebook 03
#      ▼
#   sentence vector
#      │  (5) optional projection / L2-normalisation   ← notebooks 01, 03
#      ▼
#   embedding (e.g. 384 floats)
#      │  (6) optional truncation (Matryoshka) and quantisation (int8, binary)   ← notebook 04
#      ▼
#   stored vectors + metadata (ids, model name, version)   ← notebooks 05, 09
#      │  (7) index for fast search (exact, IVF, HNSW, PQ)   ← notebook 06
#      ▼
#   query path: same steps 2 to 6 on the query (often with a different "prompt")
#      │  (8) top-k retrieval → hybrid with BM25 → rerank   ← notebook 06
#      ▼
#   results   → measured with metrics (recall, nDCG, MRR)   ← notebook 07
#             → improved by fine-tuning on your data         ← notebook 08
# ```
#
# **Two rules that prevent most real-world bugs**
# 1. Queries and documents must be embedded with the *same model, same version, same preprocessing* (unless the model is explicitly asymmetric, in which case you follow its prompt rules).
# 2. Store, next to the vectors, everything you need to reproduce them: model name and revision, dimension, whether they are normalised, the prompt used, the chunking settings. Six months from now you will not remember.

# %% [markdown]
# ## A taxonomy to keep in your head
#
# | Axis | Options | What it changes |
# |---|---|---|
# | **Static vs contextual** | static: one vector per word type (word2vec, GloVe, fastText). Contextual: vector depends on the surrounding words (BERT-style, LLM-based encoders). | Static cannot tell "bank" (river) from "bank" (money). Contextual can. Static is far cheaper. |
# | **Dense vs sparse vs multi-vector** | dense: ~256 to 4096 floats, all non-zero. Sparse: vocabulary-sized, mostly zeros (BM25, TF-IDF, SPLADE). Multi-vector: one vector per token (ColBERT). | Dense captures paraphrase; sparse captures exact terms; multi-vector is more accurate but stores far more. |
# | **Bi-encoder vs cross-encoder** | bi-encoder: embed each text independently, compare vectors. Cross-encoder: feed the pair together, output one score. | Bi-encoders can be pre-computed and indexed (fast). Cross-encoders are more accurate but must run per pair (slow), so they rerank. |
# | **Symmetric vs asymmetric** | symmetric: both sides are the same kind of text (duplicate detection). Asymmetric: short query vs long passage. | Asymmetric models often need a query prefix or instruction. Forgetting it quietly lowers quality. |
# | **Trained how** | self-supervised (predict neighbours or masked words), then contrastive (pull matching pairs together, push others apart), often with hard negatives and instructions. | This decides what "similar" means. A model trained for paraphrase is not automatically good for question-to-answer retrieval. |
#
# Today you touch every cell in that table at least once.

# %% [markdown]
# ## Smoke test
# Check your install, find your compute device, and make your first embeddings. The first run downloads about 90 MB.

# %%
import platform
import sys

import numpy as np
import torch
import transformers
import sentence_transformers

from emb_utils import get_device, set_seed

print("python               ", sys.version.split()[0], "on", platform.system())
print("numpy                ", np.__version__)
print("torch                ", torch.__version__)
print("transformers         ", transformers.__version__)
print("sentence-transformers", sentence_transformers.__version__)

DEVICE = get_device()
print("device               ", DEVICE)
set_seed(42)

# %%
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"   # 22M parameters, 384 dimensions. A classic, fast baseline.
model = SentenceTransformer(MODEL_NAME, device=DEVICE)
print(model)                          # shows the module stack: Transformer -> Pooling -> (Normalize)
print("embedding dimension:", model.get_embedding_dimension())
print("max sequence length:", model.max_seq_length, "tokens")

# %% [markdown]
# **Read the module stack above.** That printout *is* the pipeline from the map: a `Transformer` module (stages 2 to 3), a `Pooling` module (stage 4) and, for this model, a `Normalize` module (stage 5). Notebook 03 rebuilds this by hand.

# %%
sentences = [
    "The cat sat on the mat.",
    "A kitten is resting on the rug.",
    "Quarterly revenue grew by twelve percent.",
    "Sales increased 12% over the last three months.",
    "Der Hund läuft im Park.",                        # German: "The dog runs in the park."
]
emb = model.encode(sentences)
print(emb.shape, emb.dtype)
print("L2 norms:", np.linalg.norm(emb, axis=1).round(3))
sim = model.similarity(emb, emb)      # cosine similarity by default for this model
np.set_printoptions(precision=2, suppress=True)
print(sim.numpy())

# %% [markdown]
# ### Exercise 0.1: predict before you look
# Without looking at the matrix above, write down which pair of *different* sentences you expect to have the highest similarity, and which sentence you expect to be the least similar to all the others. Then check below. If you were surprised, note why: that gap between your intuition and the model is what the rest of the day is about.

# %%
# Fill in your predictions as indices into `sentences`.
my_most_similar_pair = ...      # e.g. (0, 1)
my_most_isolated_sentence = ... # e.g. 4

# %%
# Check cell: computes the actual answer. Compare with your prediction.
S = sim.numpy().copy()
np.fill_diagonal(S, -1)
i, j = np.unravel_index(S.argmax(), S.shape)
isolated = int(S.max(axis=1).argmin())
print("actual most similar pair  :", (int(i), int(j)), "score", S[i, j].round(3))
print("actual most isolated      :", isolated, "-", sentences[isolated])
print("your guesses              :", my_most_similar_pair, my_most_isolated_sentence)

# %% [markdown]
# ## Parameters you just touched
#
# | Parameter | Where | What it does | Default / typical |
# |---|---|---|---|
# | `device` | `SentenceTransformer(...)` | where the model runs: `cpu`, `cuda`, `mps` | auto-detected if omitted |
# | `max_seq_length` | model attribute | longer inputs are **silently truncated** to this many tokens | 256 for this model; check each model's card |
# | embedding dimension | fixed by model | length of each vector | 384 here |
# | `model.similarity(a, b)` | method | similarity matrix using the model's preferred function | cosine for most models; some want dot product |
#
# ### In practice
# - The truncation at `max_seq_length` is the single most common silent failure in retrieval systems: a long document is embedded using only its first 256 tokens and nobody notices. Notebook 03 shows how to detect it; notebook 09 shows how to chunk around it.
# - Pin versions (`pip freeze > requirements.lock`) and record the model **revision** (a commit hash on the Hugging Face hub) in your experiment notes. Model repos change.

# %% [markdown]
# ## Solutions
# Exercise 0.1 has no single right answer; the check cell prints the truth. Look at where the German sentence landed relative to the English ones. This model was trained mostly on English, so cross-language behaviour is a hint about language coverage, which notebook 04 returns to.
