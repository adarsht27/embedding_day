# Embeddings in a day: a hands-on project tutorial

Learn how embeddings are **made** (by hand, then with real libraries), how to **use** existing ones well, and how professionals **evaluate, search, fine-tune and ship** them. Ten Jupyter notebooks, one shared helper module, a one-page parameter cheatsheet, and a checked reading list.

Everything is runnable on a laptop CPU. The fine-tuning notebook is also GPU-friendly (for example on a lab GPU server, if you have access).

## What is in this folder

| File | Purpose |
|---|---|
| `00_setup_and_map.ipynb` | environment, the map of the whole pipeline, first embeddings |
| `01_vectors_and_geometry.ipynb` | vectors, TF-IDF, cosine versus dot product, LSA, high-dimensional geometry |
| `02_word2vec.ipynb` | skip-gram with negative sampling from scratch, then gensim and fastText, every hyperparameter |
| `03_transformer_encoder_by_hand.ipynb` | tokenise, encode, pool, normalise by hand; truncation, padding bug, pooling types |
| `04_pretrained_models_in_practice.ipynb` | choosing a model, prompts, Matryoshka truncation, quantisation, API use |
| `05_exploring_embedding_spaces.ipynb` | analogies and bias, visualisation, clustering, probes, anisotropy, hubness, storage |
| `06_vector_search.ipynb` | exact versus approximate search (IVF, HNSW, PQ), filters, BM25, hybrid, reranking |
| `07_evaluation.ipynb` | metrics from scratch, bootstrap confidence intervals, error analysis, behavioural tests |
| `08_fine_tuning.ipynb` | InfoNCE from scratch, adapters, `SentenceTransformerTrainer`, hard negatives, Matryoshka training |
| `09_capstone.ipynb` | semantic search over your own folder, plus a production checklist |
| `emb_utils.py` | helpers shared by the notebooks (caching, SciFact loader, metrics, bootstrap) |
| `CHEATSHEET.md` | every parameter, by component, on a page or three |
| `REFERENCES.md` | verified blogs, papers, videos and docs, with what to use each for |
| `requirements.txt` | packages |

The `.py` files in `py_versions/` are the same notebooks as plain text (jupytext "percent" format), handy for diffs or for opening in an editor as notebooks.

## How to run it

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                            # start it IN THIS FOLDER, so that `import emb_utils` works
```

Needs Python 3.10 or newer and internet access for the first run (models and datasets download from Hugging Face; a few are large: for example Qwen3-Embedding-0.6B is about 1.2 GB, and bge-m3 is larger still; check the model cards). Everything expensive is **cached** in `cache/`, so re-runs are quick. Delete `cache/` to start clean.

A free Hugging Face account is only needed for gated models (EmbeddingGemma). Notebook 04 explains how, and says which cell to swap or skip if you would rather not.

## How each notebook works

- Theory first, in short chunks, followed by code you can run.
- **Parameter tables** say what each knob does, a sensible default, and what breaks if you get it wrong.
- **Exercises** have `...` for you to fill in, followed by a **check cell** with assertions. Solutions are at the bottom of each notebook. Try first.
- **Prediction prompts** (for example exercise 0.1 and the experiment in notebook 02) ask you to write down what you expect before you run something. Do this; it is where much of the learning happens.
- **In practice** notes say what professionals do differently from tutorials.

## The day plan

The material is about 11 hours of work. Pick one of these.

### Plan A (recommended): one full day, then a half day

**Day 1: make and use**

| Time | Notebook | Notes |
|---|---|---|
| 09:00 to 09:30 | 00 setup and map | read the map twice |
| 09:30 to 10:30 | 01 vectors and geometry | do exercises 1.1 to 1.3 |
| 10:30 to 10:45 | break | |
| 10:45 to 12:00 | 02 word2vec | the gradient exercise is the heart of it; the text8 grid can run while you read |
| 12:00 to 13:00 | lunch | |
| 13:00 to 14:15 | 03 transformer by hand | do not skip the padding-bug section |
| 14:15 to 15:15 | 04 pretrained models in practice | read the model cards it points to |
| 15:15 to 15:30 | break | |
| 15:30 to 16:30 | 05 exploring spaces | |
| 16:30 to 17:30 | 06 vector search | the first full encoding of SciFact is the slow part on CPU |
| 17:30 to 18:15 | break / dinner | |
| 18:15 to 19:15 | 07 evaluation | the notebook you will reuse most |

**Half day 2: professional practice**

| Time | Notebook |
|---|---|
| 60 to 90 min | 08 fine-tuning (run it on a GPU if you can) |
| 90 to 120 min | 09 capstone on your own documents |
| 30 min | CHEATSHEET.md, the production checklist, and reading from REFERENCES.md |

### Plan B: everything in one day (compressed)

Skip exercises 1.3, 2.3, 4.2 and 5.4; run the word2vec grid with `USE_TEXT8 = False`; run notebook 08 only up to the first fine-tune, and read the rest; do the capstone with the built-in fallback corpus. Expect about 9 hours plus breaks.

### Plan C: you only care about using embeddings (not building them)

Read 00, skim 01, then 03 (just the pooling and truncation parts), 04, 05, 06, 07, 09. Skip 02 and 08.

## Learning tips

1. **Predict before you run.** Write a number or a sentence before each experiment, even where no cell asks you to.
2. **Break things.** Change one parameter at a time and watch what moves. The notebooks are built for this.
3. **Use your own data early.** From notebook 05 on, swap in a small pile of your own text and see whether the intuitions survive.
4. **Read the failures.** In 07, the error analysis teaches more than the averages.
5. **Use REFERENCES.md as a second pass**, not a first one. Each entry says what to use it for.

## What was and was not tested

Be aware of this when something looks odd.

- The notebooks were written and executed in a sandbox **without access to Hugging Face**. The code paths were tested end to end with small randomly initialised models, offline text corpora, and stand-in data; the library APIs were checked by inspecting the installed packages (sentence-transformers 6.3, transformers 5.27, torch 2.15). Numbers from those test runs are meaningless and are **not** quoted anywhere in the notebooks.
- **Never run before you:** every cell that downloads a real model or dataset (the pretrained models, SciFact, AllNLI, STS-B, GloVe, text8, 20 Newsgroups, the cross-encoder, bge-m3, EmbeddingGemma, Qwen3-Embedding) and the optional OpenAI API cell. If one fails, the cause is most likely a changed model name, a gated-model licence, a renamed argument in a newer library version, or a download problem. The notebooks print the library versions in notebook 00 so you can report them.
- Wherever a claim about model behaviour (for example how well a model handles negation) depends on the real model, the notebook asks you to **measure** it, not to take it on trust.
- The reading list was checked link by link, with two exceptions described at the top of `REFERENCES.md`.

## If you get stuck

- `ImportError` mentioning a moved module: check the library migration notes (links in REFERENCES.md); old import paths often still work with a warning.
- Out of memory: lower `batch_size`, `MAX_LEN`, or the subset sizes at the top of the notebook.
- Very slow on CPU: use the `N_*` size switches at the top of notebooks 04, 06 and 08.
- Results cached from an earlier setting: delete the matching file in `cache/`.
