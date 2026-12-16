# Embeddings cheatsheet: every parameter in one place

Use this after the notebooks, as a lookup. Each row says what the parameter does and what to do with it. Notebook numbers say where it is explained in full.

Library versions this was written against (December 2026): sentence-transformers 6.x, transformers 5.x, torch 2.x, faiss-cpu, gensim 4.x. Names can move between versions; when something raises an `ImportError`, check the library's migration notes.

---

## 1. The pipeline, and where each choice lives

```
text -> [clean] -> [chunk] -> [prompt/prefix] -> tokenise -> truncate/pad -> encoder
     -> pooling -> (projection/normalise) -> (truncate dims) -> (quantise)
     -> store + manifest -> index -> search (+ BM25, + filters) -> (rerank) -> evaluate
```

| Stage | Main decisions | Notebook |
|---|---|---|
| clean and chunk | chunk size, overlap, structure, context header | 09 |
| prompt | query instruction, document prefix, task prompt | 04 |
| tokenise and truncate | `max_seq_length`, silent truncation | 03 |
| encoder | model choice, precision (fp32, bf16) | 03, 04 |
| pooling | mean, CLS, last-token, max | 03 |
| normalise | L2 normalise so that cosine = dot product | 01, 03 |
| reduce | Matryoshka truncation (then re-normalise) | 04, 08 |
| quantise | int8, binary (with rescoring) | 04 |
| store | float32 `.npy`, manifest with model, dim, prompts, version | 05, 09 |
| index | exact (Flat), IVF, HNSW, PQ | 06 |
| search | dense, BM25, hybrid (RRF), filters | 06, 09 |
| rerank | cross-encoder over the top 30 to 200 | 06 |
| evaluate | recall@k, MRR, nDCG, bootstrap CIs | 07 |
| adapt | fine-tune, adapter | 08 |

---

## 2. Similarity measures

| Measure | Formula | Notes |
|---|---|---|
| dot product | `a . b` | magnitude counts; fast; equals cosine on normalised vectors |
| cosine | `a . b / (|a| |b|)` | direction only; the default for text |
| Euclidean (L2) | `|a - b|` | for unit vectors, `|a-b|^2 = 2 - 2 cos` (same ranking as cosine) |
| Hamming | number of differing bits | for binary embeddings |
| Pitfall | cosine values are **not comparable across models**; calibrate thresholds per model (07) |

---

## 3. Tokenisation and the encoder (notebook 03)

| Item | What it does | Typical advice |
|---|---|---|
| `max_seq_length` | tokens kept per text; the rest is **silently dropped** | check the model card; log how many texts exceed it; chunk instead of truncating |
| padding | makes a batch rectangular | must be **masked** in pooling (the classic bug) |
| `attention_mask` | 1 = real token, 0 = padding | use it in mean pooling |
| special tokens | `[CLS]`, `[SEP]`, etc. | included by default; some pooling relies on them |
| padding side | left or right | matters for last-token pooling |
| dtype | `float32`, `bfloat16`, `float16` | bf16/fp16 on GPU for speed; check results move little |
| batch size | memory/speed trade-off | sort by length to reduce padding |

### Pooling

| Pooling | How | Used by |
|---|---|---|
| mean | masked average of token vectors | most Sentence Transformers models |
| CLS | the first token's vector | BGE-style models |
| last-token | the last real token's vector | decoder-based embedders (for example Qwen3-Embedding) |
| max | element-wise maximum | rare |
| rule | **use what the model card says**; the wrong pooling gives plausible but worse vectors |

---

## 4. `SentenceTransformer.encode(...)` parameters (notebook 04)

| Parameter | Meaning | Advice |
|---|---|---|
| `inputs` | a string or list of strings | batch them |
| `prompt_name` / `prompt` | prefix text taken from the model's configured prompts, or given directly | **required** for models trained with instructions; keep queries and documents consistent |
| `batch_size` | texts per forward pass (default 32) | raise on GPU until memory is full |
| `show_progress_bar` | progress display | on for big jobs |
| `output_value` | `"sentence_embedding"` (default), `"token_embeddings"`, or `None` for all | token vectors for late interaction or analysis |
| `precision` | `"float32"` (default), `"int8"`, `"uint8"`, `"binary"`, `"ubinary"` | quantised output; see section 8 |
| `convert_to_numpy` / `convert_to_tensor` | output type | numpy for FAISS, tensor for torch |
| `device` | where to run | `cuda`, `mps`, `cpu` |
| `normalize_embeddings` | L2-normalise the output | **True** if you will use dot product as cosine |
| `truncate_dim` | keep the first N dimensions | only for Matryoshka-trained models |
| `pool` / `chunk_size` | multi-process encoding controls | for very large jobs |

Also: `model.encode_query(...)` and `model.encode_document(...)` apply the model's query and document prompts for you; `model.similarity(a, b)` uses the model's configured similarity; `model.get_embedding_dimension()` gives the size.

---

## 5. Model choice quick table (notebook 04)

Always re-read the model card: licences, prompts, and limits change between releases.

| Model | Dim | Max tokens | Notes |
|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | 256 | small and fast baseline; Apache-2.0 |
| `BAAI/bge-small-en-v1.5` | 384 | 512 | needs a query instruction for retrieval; MIT |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | 128 | 50 languages; short context |
| `BAAI/bge-m3` | 1024 | 8192 | 100+ languages; dense, sparse and multi-vector outputs |
| `google/embeddinggemma-300m` | 768 | 2048 | Matryoshka (512/256/128); gated; does not support fp16 |
| `Qwen/Qwen3-Embedding-0.6B` | 1024 (user-chosen 32 to 1024) | 32K | instruction-aware; `prompt_name="query"` |
| OpenAI `text-embedding-3-small` / `-large` | 1536 / 3072 | 8192 | API; `dimensions` parameter shortens output |

Decision order: language needs, length needs, licence and privacy (local or API), size and latency, **then** your own benchmark. Public leaderboards are a shortlist tool, not a verdict.

---

## 6. Index parameters (notebook 06)

| Index | Parameters | Effect |
|---|---|---|
| `IndexFlatIP` / `IndexFlatL2` | none | exact; best below roughly hundreds of thousands of vectors |
| `IndexIVFFlat` | `nlist` (clusters), `nprobe` (clusters searched) | `nlist` of about 4x to 16x the square root of N is the FAISS guideline for under 1M vectors; more `nprobe`: higher recall, slower; needs `train()` |
| `IndexHNSWFlat` | `M` (graph links), `efConstruction` (build effort), `efSearch` (query effort) | higher `M` and `ef*`: higher recall, more memory and time; no training; slower to build |
| `IndexIVFPQ` | `nlist`, `nprobe`, `m` (sub-vectors), `nbits` per code | compresses vectors strongly; recall drops; pair with exact re-scoring |
| `IndexRefineFlat` | wraps a compressed index | re-scores the shortlist with exact vectors |
| Inner product vs L2 | `METRIC_INNER_PRODUCT` for normalised cosine | be consistent with how you normalised |
| Filters | pre-filter (ID selectors, or rank inside an allowed subset) versus post-filter | post-filtering a selective filter can return fewer than `k` results |

Measure recall of the ANN index against exact search, **then** pick the fastest setting that meets your recall target.

### Sparse and hybrid

| Item | Meaning | Default |
|---|---|---|
| BM25 `k1` | term-frequency saturation | about 1.2 to 2.0 (1.5 used here) |
| BM25 `b` | length normalisation (0 none, 1 full) | 0.75 |
| RRF `k` | damping constant in `1 / (k + rank)` | 60 |
| rerank candidates | how many to rescore with a cross-encoder | 30 to 200 |

---

## 7. Metrics (notebook 07)

| Metric | Use when | Reads as |
|---|---|---|
| recall@k | candidate generation | share of relevant items found in top k |
| precision@k | users read the whole list | share of the top k that is relevant |
| MRR@k | one right answer suffices | mean of 1/rank of the first relevant |
| MAP / AP | several relevant items | order-sensitive precision summary |
| nDCG@k | graded relevance, ranking quality | discounted gain over ideal |
| success@k | quick sanity checks | any relevant in the top k |

Always report uncertainty: bootstrap confidence intervals, paired tests for system comparisons, and an honest count of queries.

---

## 8. Reduction and quantisation (notebook 04)

| Technique | Size | Do this | Caveat |
|---|---|---|---|
| float32 | 4 bytes per dim | baseline | |
| float16 / bfloat16 | 2 bytes | cast stored vectors | check recall |
| int8 | 1 byte | `precision="int8"` with calibration data | scale ranges matter |
| binary | 1 bit | `precision="ubinary"` (packed bits, equal to `np.packbits(emb > 0)`), Hamming search | **rescore the top candidates with float vectors** |
| Matryoshka truncation | fewer dims | `truncate_dim`, then **re-normalise** | only for models trained for it |
| PQ | learned codes | FAISS IVFPQ | exact re-scoring recommended |

---

## 9. word2vec / gensim parameters (notebook 02)

| Parameter | Meaning | Typical |
|---|---|---|
| `vector_size` | embedding dimension | 100 to 300 |
| `window` | context radius (dynamic window samples a smaller one per word) | 5 |
| `min_count` | ignore rarer words | 5 |
| `sg` | 1 = skip-gram, 0 = CBOW | 1 for rare words |
| `negative` | negative samples per positive | 5 to 20 |
| `ns_exponent` | exponent of the noise distribution (frequency to the 0.75) | 0.75 |
| `sample` | subsampling threshold for frequent words | 1e-3 to 1e-5 |
| `alpha`, `min_alpha` | start and end learning rates | 0.025 to 0.0001 |
| `epochs` | passes over the corpus | 5 to 20 on small corpora |
| `hs` | hierarchical softmax instead of negative sampling | 0 |
| `workers` | threads | CPU cores |
| fastText `min_n`, `max_n` | subword n-gram lengths | 3 and 6 |
| fastText `bucket` | hash buckets for n-grams | 2,000,000 |

---

## 10. Fine-tuning (notebook 08)

| Item | Meaning | Start with |
|---|---|---|
| loss | `MultipleNegativesRankingLoss` for retrieval pairs | `scale=20.0` |
| `CachedMultipleNegativesRankingLoss` | gradient caching: large effective batches in small memory | when batch size is memory-bound |
| `MatryoshkaLoss(model, loss, matryoshka_dims, matryoshka_weights, n_dims_per_step)` | trains several prefix sizes at once | include the full dimension |
| `CoSENTLoss`, `CosineSimilarityLoss` | pairs with a similarity score | STS-style data |
| `GISTEmbedLoss` | guide model filters false in-batch negatives | noisy negatives |
| `num_train_epochs` | passes | 1 to 4 |
| `per_device_train_batch_size` | batch and negatives per anchor | as large as fits |
| `learning_rate` | step size | about 2e-5 for small encoders |
| `warmup_steps` | float below 1 is a fraction of total steps (transformers v5+) | 0.1 |
| `batch_sampler` | `BatchSamplers.NO_DUPLICATES` | for in-batch-negative losses |
| `bf16` / `fp16` | mixed precision on GPU | bf16 if supported |
| `eval_strategy` | when to evaluate | `"epoch"` |
| `mine_hard_negatives(...)` | `range_min`, `range_max`, `max_score`, `absolute_margin`, `relative_margin`, `num_negatives`, `sampling_strategy`, `cross_encoder`, `output_format` | skip the top few ranks; use a margin; read the results |
| forgetting check | evaluate on a general benchmark before and after | always |

---

## 11. Common failure modes (diagnostic list)

| Symptom | Likely cause | Check |
|---|---|---|
| everything looks similar (cosines all high) | anisotropy; wrong pooling; untrained model | centre the embeddings; compare pooling (05) |
| good with short text, bad with long | silent truncation | count tokens per text (03) |
| queries retrieve the wrong kind of text | missing query prompt, or prompt on documents | model card (04) |
| scores differ between batch sizes or machines | padding not masked; dtype differences | compare against `encode` (03) |
| index returns fewer than `k` results | post-filter on a selective filter | pre-filter (06) |
| great on benchmark, poor on your data | domain shift; leakage in the benchmark | build your own golden set (07) |
| quality dropped after "optimising" | quantisation without rescoring; wrong dim truncation | re-run the evaluation (04, 07) |
| mixed old and new vectors | model or chunking changed without a rebuild | manifest check (09) |
| a few documents appear in everyone's results | hubness | k-occurrence skew (05) |
| negation, numbers, or entity swaps retrieve wrongly | known bi-encoder weakness | behavioural tests, reranker (07) |
