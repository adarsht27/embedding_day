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
# # 03 · From text to a sentence vector, by hand
# **Time: about 75 minutes.** CPU is fine. Downloads one small model (about 90 MB).
#
# This is the most important notebook of the morning. We open the box that `SentenceTransformer.encode()` hides and rebuild it, stage by stage, until our own code produces **the same numbers** as the library.
#
# ```
# text → [tokeniser] → ids + mask → [transformer] → token vectors → [pooling] → 1 vector → [normalise] → embedding
#            §1                          §2                              §3                      §4
# ```
#
# By the end you will know exactly which choices (tokeniser, `max_length`, pooling, normalisation, precision) change your embeddings, and how to detect each failure mode.

# %%
import time

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

from emb_utils import get_device, set_seed

set_seed(42)
np.set_printoptions(precision=3, suppress=True, linewidth=120)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEVICE = get_device()

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
hf_model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()          # plain transformer, no pooling head
st_model = SentenceTransformer(MODEL_NAME, device=DEVICE)                   # the library's complete pipeline
print(st_model)

# %% [markdown]
# ## 1. Tokenisation: text → integer ids
#
# Neural networks consume integers, not strings. A **tokeniser** splits text into *sub-word pieces* from a fixed vocabulary (here about 30,000 entries) and maps each to an id. This model uses **WordPiece**: common words are single tokens, rare words are split into pieces, and continuation pieces start with `##`.
#
# Two special tokens are added automatically: `[CLS]` at the start and `[SEP]` at the end.

# %%
text = "Embeddings turn unhappiness into numbers."
enc = tok(text)
print("keys        :", list(enc.keys()))
print("input_ids   :", enc["input_ids"])
print("tokens      :", tok.convert_ids_to_tokens(enc["input_ids"]))
print("attention   :", enc["attention_mask"])
print("vocab size  :", tok.vocab_size)

# %% [markdown]
# ### Tokenisers are not equally fair to every language and domain
# The *number of tokens per word* controls cost, speed, and how much of a document fits into the model's window.

# %%
samples = {
    "common English": "The weather is nice today and we walked to the park.",
    "technical English": "Immunohistochemistry revealed heterogeneous phosphorylation of tyrosine kinases.",
    "German": "Die Bundesregierung beschloss eine Mehrwertsteuersenkung für Gastronomiebetriebe.",
    "numbers/codes": "Order DE-4482-X7 cost 1,249.90 EUR on 2026-03-14.",
    "code": "for i in range(10): print(f'{i:03d}')",
}
for name, s in samples.items():
    pieces = tok.tokenize(s)
    n_words = len(s.split())
    print(f"{name:18s} words={n_words:2d} tokens={len(pieces):2d} ratio={len(pieces) / n_words:4.1f}  e.g. {pieces[:10]}")

# %% [markdown]
# ### Padding and truncation
# A batch is a rectangle, but sentences have different lengths. Shorter ones are **padded** with `[PAD]` tokens and the **attention mask** (1 = real token, 0 = padding) tells the model to ignore them. Inputs longer than the limit are **truncated**, and everything after the cut is simply never seen.

# %%
batch = tok(["Short one.", "A noticeably longer sentence, with more words in it, to force padding."],
            padding=True, truncation=True, max_length=32, return_tensors="pt")
print({k: tuple(v.shape) for k, v in batch.items()})
print("attention_mask:\n", batch["attention_mask"])
print("\nmodel_max_length stored in the tokeniser :", tok.model_max_length)
print("max_seq_length the SentenceTransformer uses:", st_model.max_seq_length)

# %% [markdown]
# Note the two different limits. The tokeniser file may advertise a larger limit (512 is common for BERT-family tokenisers), but the sentence-transformer was configured to cut inputs at its own, smaller length (the second number above). **The library's number is the one that matters for `encode()`**, and anything beyond it is silently dropped.
#
# ### Exercise 3.1: build a truncation detector
# Write `truncation_report(texts, tokenizer, max_len)` returning one dict per text with the keys `n_tokens` (including special tokens, *without* truncation), `truncated` (bool) and `lost` (number of tokens beyond the limit). Run it on your own documents whenever you start a retrieval project.

# %%
def truncation_report(texts, tokenizer, max_len):
    report = []
    for t in texts:
        n = ...
        report.append({"n_tokens": n, "truncated": ..., "lost": ...})
    return report


# %%
# Check cell
_rep = truncation_report(["hi", "word " * 1000], tok, st_model.max_seq_length)
assert _rep[0]["truncated"] is False and _rep[0]["lost"] == 0
assert _rep[1]["truncated"] is True and _rep[1]["lost"] > 0
assert _rep[1]["n_tokens"] - _rep[1]["lost"] == st_model.max_seq_length
print("truncation_report works:", _rep[1]["lost"], "tokens would be silently lost from the long text.")

# %% [markdown]
# ### Parameters: calling the tokeniser
#
# | Parameter | What it does | Typical | Pitfall |
# |---|---|---|---|
# | `padding` | `True` pad to longest in batch; `"max_length"` pad to a fixed length; `False` none | `True` | fixed padding wastes compute; for batching use longest-in-batch |
# | `truncation` | cut inputs longer than `max_length` | `True` | `False` + long input = error or garbage; **silent loss of text** when `True` |
# | `max_length` | length limit including special tokens | model's limit | cost grows with length (attention is quadratic) |
# | `return_tensors` | `"pt"` for PyTorch | `"pt"` | |
# | `add_special_tokens` | add `[CLS]`/`[SEP]` | `True` | removing them changes the embedding; models were trained with them |
# | `padding_side` (tokeniser attribute) | pad on `"right"` or `"left"` | right for encoders, **left for last-token (decoder-style) embedders** | wrong side breaks last-token pooling |

# %% [markdown]
# ## 2. The transformer: ids → one contextual vector per token
#
# The transformer stack turns each input id into a vector of size `hidden_size`, and each layer lets every token **attend** to every other token. After the final layer, each token's vector depends on the whole sentence, so "bank" in "river bank" and in "bank account" gets different vectors. That is what "contextual" means, and it is exactly what word2vec could not do.

# %%
texts = ["The cat sat on the mat.", "Embeddings are useful.", "A much longer sentence makes the batch rectangular."]
batch = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
with torch.no_grad():
    out = hf_model(**batch, output_hidden_states=True)

print("last_hidden_state:", tuple(out.last_hidden_state.shape), "= (batch, tokens, hidden_size)")
print("number of hidden-state tensors:", len(out.hidden_states), "= 1 embedding layer + one per transformer layer")
print("model config: layers =", hf_model.config.num_hidden_layers, "| heads =", hf_model.config.num_attention_heads,
      "| hidden =", hf_model.config.hidden_size, "| params =", sum(p.numel() for p in hf_model.parameters()) // 1_000_000, "M")

# %% [markdown]
# ### Seeing context at work
# Take the token "bank" in two sentences. At layer 0 (just the embedding lookup, plus a position signal) the two vectors are nearly the same. In the final layer, context has pulled them apart.

# %%
def token_vectors(sentence, word):
    b = tok(sentence, return_tensors="pt").to(DEVICE)
    toks = tok.convert_ids_to_tokens(b["input_ids"][0])
    if word not in toks:
        raise ValueError(f"'{word}' is not a single token here: {toks}")
    pos = toks.index(word)
    with torch.no_grad():
        hs = hf_model(**b, output_hidden_states=True).hidden_states
    return hs[0][0, pos], hs[-1][0, pos]            # (layer 0 vector, final layer vector)


s_money = "She deposited the cheque at the bank before lunch."
s_river = "They had a picnic on the bank of the river."
(m0, mL), (r0, rL) = token_vectors(s_money, "bank"), token_vectors(s_river, "bank")
cos = lambda a, b: F.cosine_similarity(a, b, dim=0).item()
print(f"cosine(bank_money, bank_river) at layer 0     : {cos(m0, r0):.3f}   (same word, no context yet; only position differs)")
print(f"cosine(bank_money, bank_river) at final layer : {cos(mL, rL):.3f}   (context has separated the senses)")

# %% [markdown]
# ## 3. Pooling: many token vectors → one sentence vector
#
# The transformer gives one vector per token, but search needs **one vector per text**. A **pooling** step collapses the token dimension:
#
# | Pooling | Definition | Used by |
# |---|---|---|
# | **CLS** | take the vector at the first token `[CLS]` | original BERT classification heads; BGE models |
# | **Mean** | average all real token vectors (mask out padding!) | most Sentence-Transformers models, E5, GTE |
# | **Max** | element-wise maximum over tokens | rare |
# | **Last token** | take the vector at the final real token | decoder/LLM-based embedders such as Qwen3-Embedding |
#
# **Each model is trained with one pooling mode and must be used with it.** Using another changes the geometry. The model card or the `Pooling` module in the printout above says which.
#
# ### The classic padding bug
# If you average over *all* positions, including `[PAD]`, a sentence's embedding depends on **what else is in its batch**. Same sentence, different neighbours, different vector. Let me show it.

# %%
def naive_mean(last_hidden):
    return last_hidden.mean(dim=1)                                    # WRONG: includes padding positions


def embed_hidden(sentences):
    b = tok(sentences, padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        return hf_model(**b).last_hidden_state, b["attention_mask"]


target = "The cat sat on the mat."
h_alone, m_alone = embed_hidden([target])
h_batch, m_batch = embed_hidden([target, "This second sentence is deliberately far longer than the first one, which forces padding of the first."])

print("naive mean : cosine(alone, in-batch) =", round(F.cosine_similarity(naive_mean(h_alone)[0], naive_mean(h_batch)[0], dim=0).item(), 4))

# %% [markdown]
# Below 1.0 means the same text got two different embeddings depending on its batch. Now implement the masked version.
#
# ### Exercise 3.2: masked mean pooling

# %%
def mean_pool(last_hidden, attention_mask):
    """last_hidden: (B, T, H) floats. attention_mask: (B, T) of 0/1. Return (B, H): mean over real tokens only."""
    ...


# %%
# Check cell
_h = torch.randn(3, 5, 4)
_m = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0]])
_exp = torch.stack([_h[0].mean(0), _h[1, :3].mean(0), _h[2, :1].mean(0)])
assert torch.allclose(mean_pool(_h, _m), _exp, atol=1e-6), "padding positions must not contribute"
print("mean_pool works.")
print("masked mean: cosine(alone, in-batch) =", round(F.cosine_similarity(mean_pool(h_alone, m_alone)[0], mean_pool(h_batch, m_batch)[0], dim=0).item(), 4), "(should be about 1.0)")

# %% [markdown]
# ### Exercise 3.3: last-token pooling that survives both padding sides
# LLM-based embedders (Qwen3-Embedding, for example) take the vector of the **last real token**. With *right* padding the last real token is at position `length - 1`; with *left* padding it is simply the final position. Implement a function that works for both.

# %%
def last_token_pool(last_hidden, attention_mask):
    ...


# %%
# Check cell
_h = torch.zeros(3, 5, 2)
_h[:, :, 0] = torch.arange(5).float()                      # feature 0 encodes the position
_right = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0]])
_left = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1], [0, 0, 0, 0, 1]])
assert last_token_pool(_h, _right)[:, 0].tolist() == [4.0, 2.0, 0.0]
assert last_token_pool(_h, _left)[:, 0].tolist() == [4.0, 4.0, 4.0]
print("last_token_pool works for right and left padding.")

# %% [markdown]
# ## 4. Normalisation
# The last stage scales each vector to length 1 (**L2 normalisation**). After that, dot product equals cosine similarity equals (monotonically) Euclidean distance, as you proved in notebook 01. Many models include this as a final `Normalize` module; for others you do it yourself, and for some (those trained with dot product) you should *not*. Check the model card.
#
# ## 5. Put it together and match the library
# ### Exercise 3.4: `embed_by_hand`
# Combine tokenisation, the transformer, a pooling choice and optional normalisation. Process texts in batches. Then verify that you reproduce `SentenceTransformer.encode`.

# %%
def embed_by_hand(texts, pooling="mean", max_length=None, batch_size=32, normalise=True, model=None):
    model = model or hf_model
    max_length = max_length or st_model.max_seq_length            # use the SAME limit as the library
    chunks = []
    for i in range(0, len(texts), batch_size):
        b = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(model.device)
        with torch.no_grad():
            hidden = model(**b).last_hidden_state
        if pooling == "mean":
            e = ...
        elif pooling == "cls":
            e = ...
        elif pooling == "max":
            e = ...                                              # hint: set padded positions to -inf first
        elif pooling == "last":
            e = ...
        else:
            raise ValueError(pooling)
        if normalise:
            e = ...
        chunks.append(e.float().cpu())
    return torch.cat(chunks).numpy()


# %%
# Check cell
test_texts = ["The cat sat on the mat.", "Embeddings are useful.", "A much longer sentence makes the batch rectangular, on purpose.",
              "Quarterly revenue grew by twelve percent.", "Der Hund läuft im Park."]
mine = embed_by_hand(test_texts)
theirs = st_model.encode(test_texts, normalize_embeddings=True)             # normalising twice is harmless
cos_each = (mine * theirs).sum(1)
print("per-sentence cosine(mine, library):", cos_each)
assert np.allclose(mine, theirs, atol=1e-4), "should match the library to about 4 decimal places"
print("You have reproduced SentenceTransformer.encode().")

# %% [markdown]
# ### What happens if you pick the wrong pooling?
# Predict first: this model was trained with *mean* pooling. Which pooling do you expect to separate paraphrases from non-paraphrases best? Then run the cell. The measure is the **gap** between the average cosine of paraphrase pairs and the average cosine of unrelated pairs. Bigger gap = more useful geometry.

# %%
paraphrases = [("A man is playing a guitar.", "Someone is strumming a guitar."),
               ("The company reported record profits.", "The firm announced its highest-ever earnings."),
               ("How do I reset my password?", "I forgot my password, how can I change it?"),
               ("Children are playing in the garden.", "Kids play outside in the yard.")]
unrelated = [("A man is playing a guitar.", "The company reported record profits."),
             ("How do I reset my password?", "Children are playing in the garden."),
             ("The company reported record profits.", "Kids play outside in the yard."),
             ("Someone is strumming a guitar.", "I forgot my password, how can I change it?")]


def pair_cos(pairs, pooling):
    a = embed_by_hand([p[0] for p in pairs], pooling=pooling)
    b = embed_by_hand([p[1] for p in pairs], pooling=pooling)
    return (a * b).sum(1).mean()


for pooling in ["mean", "cls", "max", "last"]:
    pp, uu = pair_cos(paraphrases, pooling), pair_cos(unrelated, pooling)
    print(f"{pooling:>5}: paraphrase={pp:.3f}  unrelated={uu:.3f}  gap={pp - uu:+.3f}")

# %% [markdown]
# (With only 8 pairs this is anecdote, not evidence. Notebook 07 shows how to make such comparisons properly.)
#
# ## 6. Parameters and trade-offs that change your embeddings
#
# | Choice | Changes the vector? | Changes speed/memory? | Guidance |
# |---|---|---|---|
# | `max_length` (truncation) | **yes**, for long texts | yes: attention cost grows roughly with length squared | set it deliberately; chunk documents so that chunks fit (notebook 09) |
# | pooling mode | **yes, a lot** | no | use the model's own |
# | normalisation | scale only; changes dot-product ranking, not cosine | no | follow the model card |
# | batch size | no (with correct masking) | yes: bigger is faster until memory runs out | 32 to 128 on GPU; smaller on CPU |
# | sorting texts by length | no | **yes**: less padding | `encode()` does this for you |
# | numeric precision (fp32, bf16, fp16) | slightly | yes: half memory, faster on GPU | verify on your data; some models break in fp16 (check the card) |
# | device | no | yes | GPU for corpora, CPU is fine for queries |
#
# Run the experiment below to measure three of these on your machine.

# %%
rng = np.random.default_rng(0)
pool_sentences = [s for pair in paraphrases + unrelated for s in pair] + test_texts
bench_texts = [" ".join(rng.choice(pool_sentences, size=int(rng.integers(1, 10)))) for _ in range(256)]
lengths = [len(tok(t)["input_ids"]) for t in bench_texts]
print(f"{len(bench_texts)} texts, token lengths: min={min(lengths)} median={int(np.median(lengths))} max={max(lengths)}")


def timeit(fn):
    t0 = time.time()
    fn()
    return time.time() - t0


# A. batch size
for bs in [1, 8, 32, 128]:
    print(f"batch_size={bs:3d}: {timeit(lambda: embed_by_hand(bench_texts, batch_size=bs)):.2f}s")

# %%
# B. sorting by length removes padding waste
order = np.argsort(lengths)
sorted_texts = [bench_texts[i] for i in order]
print(f"unsorted: {timeit(lambda: embed_by_hand(bench_texts, batch_size=32)):.2f}s | sorted by length: {timeit(lambda: embed_by_hand(sorted_texts, batch_size=32)):.2f}s")

# C. precision: bf16 halves memory. How much does the embedding change?
hf_bf16 = AutoModel.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to("cpu").eval()
hf_fp32_cpu = AutoModel.from_pretrained(MODEL_NAME).to("cpu").eval()
sample = bench_texts[:64]
e32 = embed_by_hand(sample, model=hf_fp32_cpu)
e16 = embed_by_hand(sample, model=hf_bf16)
agree = (e32 * e16).sum(1)
print(f"bf16 vs fp32 on CPU: mean cosine={agree.mean():.5f}, worst={agree.min():.5f}")

# %% [markdown]
# **Interpreting C.** A cosine of 0.999 between precisions sounds negligible, but retrieval compares *many* close candidates, so tiny shifts can reorder the top results. The professional approach: measure retrieval quality in both precisions (notebook 07) before switching.

# %% [markdown]
# ## 7. How did these vectors get their meaning? (the training story)
#
# Knowing the pipeline is half the picture; the other half is *what the weights were trained to do*. Roughly, modern sentence encoders come from three stages:
#
# 1. **Pretraining** a transformer on raw text (masked-word prediction, or next-token prediction for decoder LLMs). This gives rich token representations, but *mean-pooled raw BERT vectors are poor for similarity search*: they are dominated by a few directions and are not trained to place paraphrases close together.
# 2. **Contrastive training** on pairs (question and answer, title and body, paraphrase pairs, query and clicked document): pull matching pairs together, push all other texts in the batch apart. This is the InfoNCE loss you will code in notebook 08.
# 3. **Refinement** with hard negatives, instructions ("Represent this query for retrieving documents..."), multi-task mixtures, distillation from rerankers, and Matryoshka objectives that make truncated vectors work.
#
# Milestones worth knowing (see `REFERENCES.md`): Sentence-BERT (2019) made the siamese bi-encoder recipe standard; SimCSE (2021) showed dropout noise alone gives usable positives; E5 and BGE (2022 to 2023) scaled weakly supervised pretraining; instruction-aware and LLM-based embedders (Qwen3-Embedding, EmbeddingGemma and others, 2025) moved the frontier to decoder backbones and last-token pooling; Matryoshka representation learning (2022) made flexible dimensions mainstream.
#
# ### In practice
# - Treat the **tokeniser + max length + pooling + normalisation + prompt** as part of the model. Version them together.
# - Log the truncation rate of your corpus. If more than a few percent of chunks are truncated, change your chunking, not your model.
# - Most embedding bugs in production are *pipeline* bugs (wrong pooling, missing prefix, padding leakage, mixed models between index and query), not model-quality problems.

# %% [markdown]
# ## Summary
# - `encode()` = tokenise → transformer → pool (with the attention mask!) → normalise. You have now written each part.
# - The model's pooling mode, prompt format and length limit are part of its contract.
# - Context makes the same word's vector differ across sentences; padding must never leak into the result.
#
# **Next:** notebook 04 stops building and starts choosing, comparing and using the many pretrained models available.

# %% [markdown]
# ## Solutions
#
# **3.1**
# ```python
# n = len(tokenizer(t, add_special_tokens=True)["input_ids"])   # no truncation requested
# report.append({"n_tokens": n, "truncated": n > max_len, "lost": max(0, n - max_len)})
# ```
#
# **3.2**
# ```python
# mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
# return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
# ```
#
# **3.3**
# ```python
# left_padded = bool(attention_mask[:, -1].sum() == attention_mask.shape[0])
# if left_padded:
#     return last_hidden[:, -1]
# idx = attention_mask.sum(dim=1) - 1
# return last_hidden[torch.arange(last_hidden.shape[0], device=last_hidden.device), idx]
# ```
#
# **3.4**
# ```python
# if pooling == "mean":
#     e = mean_pool(hidden, b["attention_mask"])
# elif pooling == "cls":
#     e = hidden[:, 0]
# elif pooling == "max":
#     masked = hidden.masked_fill(b["attention_mask"].unsqueeze(-1) == 0, float("-inf"))
#     e = masked.max(dim=1).values
# elif pooling == "last":
#     e = last_token_pool(hidden, b["attention_mask"])
# ...
# if normalise:
#     e = F.normalize(e, p=2, dim=1)
# ```
# (`"last"` on an encoder with right padding is just for comparison here; real last-token models are trained with it.)
