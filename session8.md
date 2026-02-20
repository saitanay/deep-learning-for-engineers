# Session 8: Transformer Architecture Deep Dive

## Overview

Session 7 introduced the attention mechanism — the ability for every element in a sequence to look at every other element. This session puts attention into its full context: the **Transformer architecture**, the backbone of GPT, Claude, BERT, LLaMA, and virtually every major language model. You will understand how the complete architecture is assembled from attention, how models know word order without processing sequentially, and the structural difference between models that *understand* text (encoders) and models that *generate* text (decoders).

---

## Reading Material

### 8.1 The Transformer — A Stack of Blocks

At a high level, a Transformer is simply a stack of identical blocks (called "layers"). Each block refines the representations of the input sequence. GPT-3 has 96 such blocks. GPT-4 is rumoured to have hundreds.

Each block consists of two sub-components:
1. **Multi-Head Self-Attention** — the mechanism from Session 7.
2. **Feed-Forward Network** — a simple two-layer MLP applied independently to each position.

Around each sub-component, there are two critical features:
- **Residual connections (skip connections):** The input to each sub-component is added back to its output. This is the same idea from ResNet (Session 5). It helps gradients flow through deep stacks without vanishing.
- **Layer Normalisation:** Normalises the activations to keep them stable.

**The pattern for one Transformer block:**

```
input → LayerNorm → Multi-Head Attention → + (add input back) → LayerNorm → Feed-Forward → + (add back) → output
```

Stack 12, 24, 96, or more of these blocks, and you have a Transformer.

### 8.2 Multi-Head Attention — Multiple Perspectives

In Session 7, we covered single-head attention: each word generates one Query, one Key, and one Value, producing one set of attention weights. **Multi-head attention** runs multiple attention operations in parallel, each with its own learned Q/K/V weight matrices.

**Why multiple heads?** A single attention head captures one type of relationship. But language has many simultaneous relationships:
- **Syntactic:** "The cat" (article ↔ noun).
- **Semantic:** "tired" relates to "animal" (property ↔ entity).
- **Coreference:** "it" refers to "animal."
- **Positional:** "first" relates to ordering.

Each attention head can specialise in capturing a different type of relationship. In practice, researchers have found that different heads in trained models do learn to attend to different linguistic patterns.

**Mechanically:** If the model dimension is 512 and there are 8 heads, each head operates on 512/8 = 64 dimensions. The 8 heads run in parallel, and their outputs are concatenated back to 512 dimensions.

```python
import torch.nn as nn

attn = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
x = torch.randn(1, 20, 512)    # batch of 1, 20 tokens, 512 dimensions
output, weights = attn(x, x, x, need_weights=True)
print(output.shape)              # (1, 20, 512)
print(weights.shape)             # (1, 20, 20) — averaged across heads
```

### 8.3 Positional Encoding — Teaching Order to a Parallel Model

Self-attention processes all positions simultaneously and treats the input as a **set**, not a sequence. It has no inherent concept of "first word" or "last word." But word order obviously matters — "dog bites man" and "man bites dog" have very different meanings.

**Positional encoding** solves this by adding a unique signal to each position's embedding *before* it enters the Transformer. The model learns to use this signal to understand order.

**The original approach (sinusoidal):** The 2017 paper uses sine and cosine waves of different frequencies. Each position gets a unique pattern, and the mathematical properties of sine/cosine allow the model to easily learn relative positions (e.g., "two positions apart").

**Modern approach (learned):** Most current models (GPT-2, BERT) simply learn a position embedding for each position during training — a learnable vector for position 0, position 1, position 2, etc. This works well and is simpler.

**Rotary Position Embeddings (RoPE):** Used in LLaMA and many modern models. Instead of adding a position vector, RoPE rotates the Q and K vectors based on their position. This encodes relative position information directly into the attention computation and generalises better to sequence lengths not seen during training.

```python
# Simplified: adding learned positional embeddings
max_seq_len = 512
d_model = 256
pos_embedding = nn.Embedding(max_seq_len, d_model)

positions = torch.arange(seq_len)               # [0, 1, 2, ..., seq_len-1]
x = token_embeddings + pos_embedding(positions)  # add position info to each token
```

### 8.4 Encoders vs. Decoders

The original Transformer paper has both an **encoder** and a **decoder**. Modern models typically use one or the other:

**Encoder-only (e.g., BERT):**
- Processes the entire input at once.
- Every token can attend to every other token (bidirectional).
- Used for **understanding** tasks: classification, named entity recognition, semantic search.
- "Read and comprehend the text."

**Decoder-only (e.g., GPT, Claude, LLaMA):**
- Generates output one token at a time (left to right).
- Each token can only attend to tokens *before* it (causal/masked attention). It cannot peek at future tokens.
- Used for **generation** tasks: text completion, chat, code generation.
- "Write the next word, given everything so far."

**The causal mask:** In decoder models, a triangular mask is applied to the attention scores so that position 5 can attend to positions 0-4 but not 6 onwards. This is what makes it "autoregressive" — it generates one token at a time, always looking only backward.

**Encoder-decoder (e.g., T5, the original Transformer):**
- The encoder processes the full input (bidirectional).
- The decoder generates output one token at a time, but also attends to the encoder's output ("cross-attention").
- Used for tasks where input and output are different sequences: translation, summarisation.

### 8.5 How GPT Generates Text

Putting it all together, here is how a decoder-only model like GPT generates text:

1. **Tokenise** the input prompt into tokens (subwords).
2. **Embed** each token and add positional encoding.
3. Pass through N Transformer blocks (each: masked self-attention → feed-forward).
4. The output at the **last position** is passed through a final linear layer to produce logits over the entire vocabulary (e.g., 50,000 possible next tokens).
5. Apply Softmax (with temperature) to get a probability distribution.
6. **Sample** the next token from that distribution (or take the argmax for greedy decoding).
7. Append the new token to the sequence and repeat from step 2.

This is the loop that runs every time you interact with ChatGPT, Claude, or any LLM. Each response is generated one token at a time, left to right.

### 8.6 Scale: What Makes Modern Models "Large"

| Model | Year | Parameters | Layers | Attention Heads | Context Length |
|-------|------|-----------|--------|----------------|----------------|
| GPT-2 | 2019 | 1.5B | 48 | 25 | 1,024 tokens |
| GPT-3 | 2020 | 175B | 96 | 96 | 2,048 tokens |
| LLaMA 2 | 2023 | 70B | 80 | 64 | 4,096 tokens |
| GPT-4 | 2023 | ~1.8T (est.) | Unknown | Unknown | 128K tokens |

The architecture is the same stack of Transformer blocks — what changes is the scale (more layers, wider dimensions, longer context) and the training data (trillions of tokens).

---

## Additional Learning Resources

1. **[Jay Alammar — "The Illustrated Transformer"](https://jalammar.github.io/illustrated-transformer/)** — The definitive visual guide. If you read one thing about Transformers, make it this.

2. **[Andrej Karpathy — "Let's build GPT: from scratch, in code, spelled out" (YouTube, 2 hrs)](https://www.youtube.com/watch?v=kCc8FmEb1nY)** — Karpathy builds a working GPT from scratch in Python. One of the most valuable ML videos ever made. Watch at 1.5x.

3. **[3Blue1Brown — "How large language models work, a visual intro" (YouTube)](https://www.youtube.com/watch?v=wjZofJX0v4M)** — Visual walkthrough of Transformers and LLMs from the ground up.

4. **[Harvard NLP — "The Annotated Transformer"](https://nlp.seas.harvard.edu/annotated-transformer/)** — A line-by-line annotated implementation of the Transformer in PyTorch. Read this when you want to map the concepts to actual code.

5. **[Jay Alammar — "The Illustrated GPT-2"](https://jalammar.github.io/illustrated-gpt2/)** — Visual guide specifically focused on decoder-only Transformers and how GPT generates text.

6. **[HuggingFace — NLP Course, Chapter on Transformers](https://huggingface.co/learn/nlp-course/chapter1)** — Free, practical course covering Transformer concepts and how to use pre-trained models with the HuggingFace library.

---

## Take-Home Exercises

> **Total estimated time: ~4 hours**

### Exercise 1: Use a Pre-Trained Transformer for Classification (1 hour)

Use HuggingFace's `transformers` library to fine-tune a pre-trained BERT model for sentiment classification:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset

dataset = load_dataset("imdb")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
```

1. Tokenise the IMDB dataset using the BERT tokeniser (truncate to 256 tokens).
2. Fine-tune for 2 epochs using HuggingFace's `Trainer` class (or write your own training loop).
3. Evaluate on the test set and report accuracy.
4. Compare this accuracy to your LSTM from Session 6 and your attention model from Session 7.

**Target:** 90%+ accuracy with minimal effort (BERT was pre-trained on massive amounts of text).

**Deliverable:** Code, accuracy, and a brief comparison to the LSTM and attention models.

### Exercise 2: Explore GPT-2 Text Generation (1 hour)

Use GPT-2 to generate text and observe Transformer behaviour:

```python
from transformers import GPT2LMHeadModel, GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")
```

1. Generate text completions for these prompts:
   - "The future of artificial intelligence is"
   - "In a galaxy far far away,"
   - "The recipe for a perfect chocolate cake begins with"
2. Generate each prompt with three different temperatures: `0.3`, `0.7`, and `1.2`. Use `model.generate(... , do_sample=True, temperature=T, max_new_tokens=100)`.
3. Compare the outputs. How does temperature affect creativity vs. coherence?
4. Try different `top_k` values (10, 50, 0) at temperature 1.0. How does this affect the output?

**Questions:**
1. At temperature 0.3, what do you notice about the text? Is it repetitive?
2. At temperature 1.2, what happens? Is the text still coherent?
3. What combination of temperature and top_k produces the best-sounding text?

**Deliverable:** Generated samples at different settings, with observations.

### Exercise 3: Visualise Attention in BERT (1.5 hours)

Use the `bertviz` library to see what BERT's attention heads actually look at:

```bash
pip install bertviz
```

```python
from bertviz import head_view
from transformers import BertModel, BertTokenizer

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased", output_attentions=True)

sentence = "The cat sat on the mat because it was tired."
inputs = tokenizer(sentence, return_tensors="pt")
outputs = model(**inputs)
attention = outputs.attentions    # tuple of attention weights, one per layer
```

1. Use `bertviz.head_view` to visualise the attention patterns for the sentence above.
2. Look at different layers and heads. Can you find:
   - A head that links "it" to "cat" (coreference)?
   - A head that links adjacent words (local syntax)?
   - A head that attends broadly to all words (global context)?
3. Try 2-3 more sentences and note interesting patterns.

**Questions:**
1. Do the attention patterns differ between early layers (1-3) and later layers (10-12)?
2. Does the `[CLS]` token (first position) have a distinctive attention pattern?
3. Based on what you see, does BERT seem to "understand" the sentence structure?

**Deliverable:** Screenshots or saved visualisations from bertviz, with observations about attention patterns at different layers and heads.

### Bonus Exercise: Build a Tiny Transformer Block (optional, 30 min)

Assemble one Transformer block from PyTorch components:

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # Self-attention with residual connection
        attn_out, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        x = x + attn_out
        # Feed-forward with residual connection
        x = x + self.ff(self.ln2(x))
        return x
```

1. Create a `TransformerBlock(d_model=128, n_heads=4)`.
2. Feed in a random tensor of shape `(1, 20, 128)` (1 batch, 20 tokens, 128 dimensions).
3. Verify the output shape is the same as the input.
4. Stack 4 blocks using `nn.Sequential` and run data through all of them. This is a mini-Transformer.
5. Count the total parameters. How does it scale as you add more blocks?

**Deliverable:** Code with parameter counts for 1, 4, and 8 blocks.
