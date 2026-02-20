# Session 7: The Paradigm Shift — Attention Mechanisms

## Overview

In Session 6, you learned that RNNs process sequences one step at a time, carrying a hidden state forward like a game of telephone. This works for short sequences, but information degrades over distance, and the sequential nature prevents GPU parallelism. **Attention** solves both problems by allowing the model to look at the entire sequence at once and directly connect any two positions — regardless of distance. This single idea, introduced in the 2017 paper "Attention Is All You Need," is the foundation of GPT, Claude, BERT, and every major language model today.

---

## Reading Material

### 7.1 The Problem That Attention Solves

Consider translating a long English sentence to French. With an RNN encoder-decoder, the encoder reads the entire English sentence and compresses it into a single hidden state vector. The decoder then generates French words from that one vector.

The bottleneck is obvious: *everything* the model knows about a 50-word sentence must be squeezed into a single fixed-size vector. Important details inevitably get lost, especially from the beginning of the sentence.

**Attention** removes this bottleneck by letting the decoder look back at *every* encoder hidden state at each decoding step, rather than relying on just the final summary. When generating the French word for "cat," the decoder can directly attend to the English word "cat" — even if it appeared 30 words earlier.

### 7.2 Self-Attention — Every Word Looks at Every Other Word

The original attention mechanism was used between an encoder and a decoder. **Self-attention** takes this further: every element in a *single* sequence attends to every other element in that same sequence.

**Why this matters:** Consider the sentence "The animal didn't cross the street because **it** was too tired." What does "it" refer to? The animal. A human knows this because "tired" is a property of animals, not streets. Self-attention lets the model make this connection by allowing "it" to attend strongly to "animal" and weakly to "street."

**How it works, conceptually:**

For each word in the sequence, self-attention asks: "How relevant is every other word to understanding *this* word?" It then creates a new representation of each word that is a **weighted blend** of all the words, where the weights reflect relevance.

After self-attention, the representation of "it" is no longer just about the word "it" — it now contains information pulled from "animal," "tired," and whatever else was relevant in the context.

### 7.3 Queries, Keys, and Values (QKV)

The mechanics of attention use three concepts borrowed from database retrieval:

- **Query (Q):** "What am I looking for?" — Each word generates a query that represents what information it needs.
- **Key (K):** "What do I contain?" — Each word generates a key that advertises what information it offers.
- **Value (V):** "Here is my actual content." — Each word generates a value that holds the information to be retrieved.

**The process:**

1. Every word in the sequence is transformed into three vectors: Q, K, and V (by multiplying by three different learned weight matrices).
2. For each word, compute how well its **query** matches every other word's **key**. This produces an **attention score** for each pair.
3. Convert the scores into weights (using Softmax, so they sum to 1).
4. For each word, compute a weighted sum of all **values**, using the attention weights. This is the output — a context-enriched representation.

**The database analogy:** Think of it like a search engine. You type a query ("tired animal"). The search engine compares your query against the keys (titles/tags) of every document. The documents with the best-matching keys get the highest relevance scores. Then you receive a blended summary of the values (actual content) from the most relevant documents.

### 7.4 Scaled Dot-Product Attention

The specific attention mechanism used in Transformers is called **scaled dot-product attention**:

1. Compute attention scores by taking the dot product of each query with all keys.
2. Divide by the square root of the key dimension (this prevents the dot products from becoming extremely large, which would cause Softmax to produce very peaked distributions and hurt gradient flow).
3. Apply Softmax to get weights.
4. Multiply by values.

**In code (simplified):**

```python
import torch
import torch.nn.functional as F

def attention(Q, K, V):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / (d_k ** 0.5)    # dot product, scaled
    weights = F.softmax(scores, dim=-1)                   # normalise to probabilities
    output = weights @ V                                   # weighted sum of values
    return output, weights
```

That is the entire core of the attention mechanism — roughly 4 lines of code. The rest of the Transformer architecture is built around this.

### 7.5 Why Attention Beats RNNs

| | RNN/LSTM | Attention |
|---|---|---|
| **Long-range dependencies** | Information degrades over distance | Any two positions connect directly |
| **Parallelism** | Must process sequentially (step by step) | All positions processed simultaneously |
| **Training speed** | Slow on GPUs | Highly parallelisable, much faster |
| **Interpretability** | Hidden state is opaque | Attention weights show what the model "looks at" |

The ability to process all positions in parallel is what made it possible to train on massive datasets and scale to the models we have today. An RNN processing a 1,000-word document takes 1,000 sequential steps. Self-attention processes all 1,000 words in one parallel step.

### 7.6 Visualising Attention

One of the most practical benefits of attention is **interpretability**. You can extract the attention weights and see exactly which words the model is focusing on when making a prediction.

For example, in the sentence "The movie was absolutely terrible and I hated every minute of it," a sentiment classifier's attention weights might show high values on "terrible," "hated," and "absolutely" — confirming the model is looking at the right signals.

This is a real tool used in practice: when a model makes a surprising prediction, you can inspect the attention weights to understand *why* and catch potential issues.

---

## Additional Learning Resources

1. **[Jay Alammar — "The Illustrated Transformer"](https://jalammar.github.io/illustrated-transformer/)** — The gold standard visual guide to the Transformer architecture. Explains attention step by step with excellent diagrams. Read this before or alongside Session 8.

2. **[3Blue1Brown — "Attention in Transformers, visually explained" (YouTube, 26 min)](https://www.youtube.com/watch?v=eMlx5fFNoYc)** — Stunning visual explanation of how attention works, including QKV mechanics.

3. **["Attention Is All You Need" — Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762)** — The original paper that introduced the Transformer. Sections 1-3 are accessible and worth reading even if you skip the experiments.

4. **[Jay Alammar — "Visualizing A Neural Machine Translation Model (Attention)"](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/)** — A visual guide to the original encoder-decoder attention mechanism (pre-Transformer). Good for understanding the progression from RNNs to attention.

5. **[Lilian Weng — "Attention? Attention!"](https://lilianweng.github.io/posts/2018-06-24-attention/)** — Comprehensive blog post covering the evolution of attention mechanisms from soft attention to self-attention.

6. **[Harvard NLP — "The Annotated Transformer"](https://nlp.seas.harvard.edu/annotated-transformer/)** — A line-by-line annotated implementation of the Transformer in PyTorch. Perfect for when you want to see exactly how the paper translates to code.

---

## Take-Home Exercises

> **Total estimated time: ~4 hours**

### Exercise 1: Implement Attention from Scratch (1.5 hours)

Build a working self-attention mechanism step by step:

1. **Setup:** Create a fake sequence of 4 "words," each represented as a vector of size 8 (so the input tensor is shape `(4, 8)`). These represent 4 word embeddings.

2. **Create Q, K, V:** Define three weight matrices `W_Q`, `W_K`, `W_V` of shape `(8, 8)` (using `torch.randn`). Multiply the input by each to get Q, K, and V matrices.

3. **Compute attention scores:** Compute `Q @ K.T`, then divide by `sqrt(8)`. This gives a `(4, 4)` matrix where position `(i, j)` represents how much word `i` attends to word `j`.

4. **Apply Softmax:** Along the last dimension to convert scores into weights (each row sums to 1).

5. **Compute output:** Multiply the weights by V. Each word's output is now a blend of all words' values, weighted by relevance.

6. **Inspect the weights:** Print the `(4, 4)` attention weight matrix. Which word attends most to which other word?

**Now use PyTorch's built-in:** Verify your output matches `torch.nn.functional.scaled_dot_product_attention(Q, K, V)`.

**Deliverable:** Code showing each step, the attention weight matrix, and verification against PyTorch's implementation.

### Exercise 2: Attention-Based Sentiment Classifier (1.5 hours)

Build a sentiment classifier that uses attention instead of an LSTM:

1. Use the IMDB dataset (same as Session 6).
2. **Architecture:**
   - Embedding layer: `nn.Embedding(vocab_size, 64)`
   - Apply self-attention to the embedded sequence using `nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)`.
   - **Pool:** Average the output across the sequence dimension to get a single vector per review.
   - Dense layer → Sigmoid for binary classification.
3. Train for 5 epochs with Adam (lr=0.001).
4. Compare test accuracy against your LSTM classifier from Session 6.

**Questions:**
1. Which model achieves higher accuracy — LSTM or attention?
2. Is the attention model faster to train per epoch? Why?
3. Try increasing the sequence length from 200 to 500 tokens. Does the attention model handle the longer sequences better than the LSTM?

**Deliverable:** Code, accuracy comparison, and written answers.

### Exercise 3: Visualise Attention Weights (45 min)

Using your attention classifier from Exercise 2:

1. Pick 3 test reviews (ideally with clear positive/negative sentiment).
2. Extract the attention weights from the `nn.MultiheadAttention` layer (pass `need_weights=True`).
3. For each review, create a heatmap (using `matplotlib` or `seaborn`) showing which words attend to which other words. Display the first 30 words of each review on both axes.
4. For the **average attention** (averaged across heads), identify the top 5 most-attended-to words in each review. Do they correspond to sentiment-bearing words?

**Deliverable:** Three attention heatmaps and observations about which words receive the most attention.

### Bonus Exercise: Positional Information (optional, 15 min)

Self-attention has no built-in sense of word order — it treats the input as a *set*, not a sequence. Try this experiment:

1. Take a test review and randomly shuffle the word order.
2. Feed both the original and shuffled versions into your attention classifier.
3. Compare the predictions. Are they the same?

If they are very similar, the model is not using word order effectively. This motivates **positional encoding**, which is covered in Session 8.

**Deliverable:** Predictions on original vs. shuffled inputs, with a brief comment on the result.
