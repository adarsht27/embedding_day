# References

Every link in sections 1 to 9 was opened in December 2026 while this tutorial was being written, and its title and topic matched (the Sentence Transformers training page loaded only partially, so its title is the only thing confirmed). Pages move, so if one is gone, search for its title. A few well-known works are listed **without a link** at the end because their pages could not be verified from here.

The notes say *what to use each one for*. Popular is not always best: the picks below are chosen for how well they explain a component, not for how often they are shared.

Reading order for a single day: do the notebooks first, and open a reference only when a notebook's topic is still unclear. The "Start here" row in each section is the one to read first.

---

## 1. Intuition: what an embedding is

| Resource | Use it for |
|---|---|
| [What are embeddings, by Vicki Boykis](https://vickiboykis.com/what_are_embeddings/) | **Start here.** A long, careful, free book-length essay on embeddings from the perspective of someone who builds recommender and search systems. Good on history and on how embeddings are used in practice. |
| [Embeddings, explained by Simon Willison (2023)](https://simonwillison.net/2023/Oct/23/embeddings/) | A practitioner's talk transcript: concrete uses (semantic search, related-content, clustering) and small experiments you can copy. |
| [Google Machine Learning Crash Course: Embeddings](https://developers.google.com/machine-learning/crash-course/embeddings) | A short, interactive course module; good for the geometry intuition (notebook 01). |
| [Speech and Language Processing, chapter 5, "Embeddings" (Jurafsky and Martin)](https://web.stanford.edu/~jurafsky/slp3/5.pdf) | The textbook treatment: sparse and dense vectors, TF-IDF, word2vec, cosine, and evaluation. Free draft; the version checked was dated August 2026. Read alongside notebooks 01 and 02. |

## 2. word2vec and word embeddings (notebook 02)

| Resource | Use it for |
|---|---|
| [The Illustrated Word2vec, Jay Alammar](https://jalammar.github.io/illustrated-word2vec/) | **Start here.** The clearest visual walk-through of skip-gram and negative sampling. |
| [StatQuest: Word Embedding and Word2Vec, Clearly Explained (video)](https://www.youtube.com/watch?v=viZrOnJclY0) | A slow, step-by-step video if you prefer to watch. |
| [Stanford CS224N, Winter 2021, Lecture 1: word vectors (video)](https://www.youtube.com/watch?v=rmVRLeJRkl4) | University-level treatment with the maths; pair it with the exercise on gradients in notebook 02. |
| [Mikolov et al., *Efficient Estimation of Word Representations in Vector Space* (2013)](https://arxiv.org/abs/1301.3781) | The original word2vec paper (CBOW and skip-gram). |
| [Mikolov et al., *Distributed Representations of Words and Phrases and their Compositionality* (2013)](https://arxiv.org/abs/1310.4546) | Where negative sampling and frequent-word subsampling are introduced. |
| [GloVe project page (Stanford)](https://nlp.stanford.edu/projects/glove/) | The GloVe method and pretrained vectors. |
| [Caselles-Dupré et al., *Word2vec applied to Recommendation: Hyperparameters Matter* (2018)](https://arxiv.org/abs/1804.04212) | Evidence that the default hyperparameters are often wrong outside text; a good lesson for any non-text use of embeddings. |

## 3. Sentence and text embeddings (notebooks 03, 04)

| Resource | Use it for |
|---|---|
| [3Blue1Brown, *Transformers, the tech behind LLMs* (video)](https://www.youtube.com/watch?v=wjZofJX0v4M) | **Start here** for a visual understanding of the transformer that sits inside an embedding model. |
| [Andrej Karpathy, *Let's build the GPT Tokenizer* (video)](https://www.youtube.com/watch?v=zduSFxRajkE) | Tokenisation from scratch; explains many surprises (numbers, spelling, other languages). |
| [Reimers and Gurevych, *Sentence-BERT* (2019)](https://arxiv.org/abs/1908.10084) | The paper behind the Sentence Transformers library: why siamese encoders make semantic search practical. |
| [Gao et al., *SimCSE* (2021)](https://arxiv.org/abs/2104.08821) | A very simple contrastive recipe; useful for understanding how training signals shape embeddings. |
| [Wang et al., *Text Embeddings by Weakly-Supervised Contrastive Pre-training* (E5, 2022)](https://arxiv.org/abs/2212.03533) | How large-scale weak supervision produces general-purpose embedding models, and why the `query:` and `passage:` prefixes exist. |
| [Xiao et al., *C-Pack* (BGE models, 2023)](https://arxiv.org/abs/2309.07597) | The paper behind the BGE family. |
| [Chen et al., *M3-Embedding* (BGE-M3, 2024)](https://arxiv.org/abs/2402.03216) | Multilingual, multi-functional (dense, sparse, multi-vector), long-input embeddings. |
| [Qwen3 Embedding technical report (2025)](https://arxiv.org/abs/2506.05176) | A recent decoder-based embedding model family; instruction-aware, last-token pooling. |
| [EmbeddingGemma technical report (2025)](https://arxiv.org/abs/2509.20354) | A small, recent multilingual embedder with Matryoshka dimensions (see its model card for limits and licence). |
| [Khattab and Zaharia, *ColBERT* (2020)](https://arxiv.org/abs/2004.12832) | The multi-vector, late-interaction alternative to single-vector embeddings. |
| [OpenAI embeddings guide](https://developers.openai.com/api/docs/guides/embeddings) | API usage, the `dimensions` parameter, and the vendor's own guidance. |
| [Sentence Transformers documentation](https://www.sbert.net/) | The reference for every function used in this tutorial. Its migration guide is worth reading if you hit import warnings. |

### Model cards (read before using any model)

| Model | Card |
|---|---|
| all-MiniLM-L6-v2 | [huggingface.co/sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| paraphrase-multilingual-MiniLM-L12-v2 | [huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) |
| bge-small-en-v1.5 | [huggingface.co/BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| bge-m3 | [huggingface.co/BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) |
| embeddinggemma-300m | [huggingface.co/google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m) (gated: accept the licence first) |
| Qwen3-Embedding-0.6B | [huggingface.co/Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) |

## 4. Making embeddings smaller and faster (notebook 04)

| Resource | Use it for |
|---|---|
| [Hugging Face blog: Introduction to Matryoshka Embedding Models](https://huggingface.co/blog/matryoshka) | **Start here** for truncating dimensions. |
| [Kusupati et al., *Matryoshka Representation Learning* (2022)](https://arxiv.org/abs/2205.13147) | The original paper. |
| [Hugging Face blog: Binary and Scalar Embedding Quantization for Significantly Faster and Cheaper Retrieval](https://huggingface.co/blog/embedding-quantization) | Int8 and binary quantisation with rescoring, including measured trade-offs. |

## 5. Vector search (notebook 06)

| Resource | Use it for |
|---|---|
| [FAISS wiki: Guidelines to choose an index](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index) | **Start here.** The authors' own rules of thumb (for example, how to pick the IVF cluster count). |
| [Pinecone: Faiss, the Missing Manual](https://www.pinecone.io/learn/series/faiss/) | A long, readable series on the index types, with experiments. |
| [Johnson, Douze, Jégou, *Billion-scale similarity search with GPUs* (the Faiss paper, 2017)](https://arxiv.org/abs/1702.08734) | The engineering behind Faiss. |
| [Malkov and Yashunin, *HNSW* (2016)](https://arxiv.org/abs/1603.09320) | The graph-based index paper; read the introduction and the parameter section. |
| [ANN-Benchmarks](https://ann-benchmarks.com/) | Independent speed and recall curves for many libraries. Read the methodology before trusting a ranking. |

## 6. Retrieval systems in practice: chunking, hybrid search, RAG (notebooks 06, 09)

| Resource | Use it for |
|---|---|
| [Anthropic: Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) | **Start here.** A concrete, measured recipe: context for each chunk, plus BM25 and reranking. The cheap header version in notebook 09 is a simplified relative of it. |
| [Pinecone: Chunking Strategies for LLM Applications](https://www.pinecone.io/learn/chunking-strategies/) | A survey of chunking approaches with their trade-offs. |
| [Eugene Yan: Patterns for Building LLM-based Systems and Products](https://eugeneyan.com/writing/llm-patterns/) | A practitioner's catalogue of patterns, including retrieval, evaluation, and guardrails. |
| [Thakur et al., *BEIR* (2021)](https://arxiv.org/abs/2104.08663) | Why a model that wins on one benchmark can lose elsewhere; origin of SciFact as used here. |

## 7. Evaluation (notebook 07)

| Resource | Use it for |
|---|---|
| [Hamel Husain: Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/) | **Start here.** A working practitioner's argument for evaluation first, with a concrete process. |
| [MTEB: Massive Text Embedding Benchmark (paper, 2022)](https://arxiv.org/abs/2210.07316) | What the leaderboard measures and what it does not. |
| [MTEB on GitHub](https://github.com/embeddings-benchmark/mteb) | The code to run standard tasks on your own model. |
| [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) | A shortlist tool. Check the task mix and whether results are self-reported. |
| [Weller et al., *On the Theoretical Limitations of Embedding-Based Retrieval* (LIMIT, 2025)](https://arxiv.org/abs/2508.21038) | Why single-vector embeddings have structural limits on some combinations of relevant documents; motivates hybrid and multi-vector approaches. |

## 8. Training and fine-tuning (notebook 08)

| Resource | Use it for |
|---|---|
| [Hugging Face blog: Training and Finetuning Embedding Models with Sentence Transformers (v3)](https://huggingface.co/blog/train-sentence-transformers) | **Start here.** The trainer, datasets, losses and evaluators, with a worked example. (The notebook uses the current v6 import paths; the ideas are unchanged.) |
| [Sentence Transformers: training overview](https://www.sbert.net/docs/sentence_transformer/training_overview.html) | The documentation for the trainer, loss table, and dataset formats. |
| [Hugging Face blog: Train 400x faster Static Embedding Models](https://huggingface.co/blog/static-embeddings) | An alternative family: very fast static embeddings and when they are good enough. |
| [van den Oord et al., *Representation Learning with Contrastive Predictive Coding* (2018)](https://arxiv.org/abs/1807.03748) | Where the InfoNCE loss comes from. |
| [Wang and Isola, *Alignment and Uniformity on the Hypersphere* (2020)](https://arxiv.org/abs/2005.10242) | A useful way to think about what a contrastive loss optimises. |
| [Lilian Weng: Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/) | A broad, well-organised overview of losses and negative-sampling strategies. |

## 9. How embeddings are used in industry

| Resource | Use it for |
|---|---|
| [Covington et al., *Deep Neural Networks for YouTube Recommendations* (RecSys 2016)](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/) | A classic two-stage design: candidate generation with learned embeddings, then ranking. |
| [Ying et al., *PinSage* (2018)](https://arxiv.org/abs/1806.01973) | Graph-based embeddings at Pinterest scale; shows how engineering constraints shape a method. |
| [Eugene Yan's patterns post (above)](https://eugeneyan.com/writing/llm-patterns/) | Surveys how many teams structure retrieval and evaluation. |
| [Hamel Husain on evals (above)](https://hamel.dev/blog/posts/evals/) | The habits of looking at data and building evaluation before features. |

**Recurring lessons across these sources:** start simple and measure; hybrid retrieval beats dense-only on many real corpora; most failures come from data and chunking, not from the model; keep a golden set; log queries and read failures; plan for re-embedding.

---

## Works known to exist, but not link-checked here

These are cited by name only. Search for the title.

- Levy and Goldberg, *Neural Word Embedding as Implicit Matrix Factorization* (NeurIPS 2014): shows that skip-gram with negative sampling implicitly factorises a shifted pointwise-mutual-information matrix (referenced in notebook 02).
- Cormack, Clarke and Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods* (SIGIR 2009): the origin of RRF with `k = 60` (notebook 06).
- Airbnb's work on embeddings for search ranking (KDD 2018): a widely discussed industry case study of training embeddings on user behaviour, which is a different data source from text.

## Tools used in this tutorial

(Project homepages, listed for convenience; these were not individually checked.)

[sentence-transformers](https://www.sbert.net/), [Hugging Face Transformers](https://huggingface.co/docs/transformers), [FAISS](https://github.com/facebookresearch/faiss), [gensim](https://radimrehurek.com/gensim/), [rank_bm25](https://pypi.org/project/rank-bm25/), [scikit-learn](https://scikit-learn.org/), [umap-learn](https://umap-learn.readthedocs.io/), [mteb](https://github.com/embeddings-benchmark/mteb).

Datasets: [SciFact in the MTEB collection](https://huggingface.co/datasets/mteb/scifact), [AllNLI](https://huggingface.co/datasets/sentence-transformers/all-nli), [STS Benchmark](https://huggingface.co/datasets/sentence-transformers/stsb).
