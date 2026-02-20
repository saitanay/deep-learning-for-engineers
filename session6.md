# Session 6: Processing Sequential Data — RNNs & LSTMs

## Overview

CNNs excel at spatial data because they exploit the structure of images (nearby pixels are related). But what about data where the order matters — text, time series, audio, stock prices? You cannot shuffle the words in a sentence without changing its meaning. This session covers **Recurrent Neural Networks (RNNs)** and **Long Short-Term Memory (LSTM)** networks, which were the dominant approach to sequential data before Transformers took over. Understanding them is essential context for appreciating *why* Transformers were such a breakthrough (Sessions 7-8).

---

## Reading Material

### 6.1 The Challenge of Sequential Data

Consider the sentence: "The cat sat on the ___."

To predict the next word, you need to remember all the previous words, not just the last one. A standard MLP has no concept of order — if you fed it the words one at a time, it would treat each word independently with no memory of what came before.

Sequential data requires a network that can:
1. Process inputs one step at a time (word by word, time step by time step).
2. Maintain a **memory** of what it has seen so far.
3. Use that memory to inform its current output.

### 6.2 Recurrent Neural Networks (RNNs) — Networks with Loops

An RNN processes a sequence by maintaining a **hidden state** — a vector that acts as the network's memory. At each time step:

1. The RNN receives the current input (e.g., one word) **and** the hidden state from the previous step.
2. It combines them to produce a new hidden state.
3. The new hidden state is both the output of this step and the memory carried forward to the next step.

**The key idea:** The same weights are used at every time step. The RNN is literally the same neural network being applied over and over, with the hidden state acting as a running summary of everything seen so far.

**Analogy:** Imagine reading a book one word at a time. After each word, you update your mental understanding of the story (your "hidden state"). By the time you reach the end of a sentence, your understanding reflects the entire sentence — not just the last word.

**In PyTorch:**

```python
import torch
import torch.nn as nn

rnn = nn.RNN(input_size=10, hidden_size=32, batch_first=True)

# A sequence of 5 time steps, each with 10 features, batch size 1
x = torch.randn(1, 5, 10)
output, final_hidden = rnn(x)

print(output.shape)        # (1, 5, 32) — hidden state at each time step
print(final_hidden.shape)  # (1, 1, 32) — the final hidden state (the "summary")
```

### 6.3 The Vanishing Gradient Problem

RNNs have a critical flaw: they struggle with **long sequences**.

When training with backpropagation, the gradient has to flow backward through every time step. If the sequence has 100 steps, the gradient passes through 100 multiplications. With each multiplication, the gradient tends to either:
- **Shrink** (vanish) — the network "forgets" early inputs because their gradient signal is too weak to cause meaningful weight updates. The model acts as if the first 80 words of a 100-word paragraph do not exist.
- **Explode** — the gradient grows uncontrollably, destabilising training.

**Practical result:** A vanilla RNN can typically handle sequences of 10-20 steps reasonably well, but performance degrades sharply on longer sequences. This is a fundamental architectural limitation.

### 6.4 LSTMs — Learning What to Remember and What to Forget

**Long Short-Term Memory (LSTM)** networks were designed specifically to solve the vanishing gradient problem. The key insight is to give the network explicit mechanisms to **control** what information flows through its memory.

An LSTM cell has three **gates** — think of them as valves that control information flow:

1. **Forget gate:** Looks at the current input and the previous hidden state, and decides what information in the memory to *throw away*. ("I read a period and a new subject — I can forget some details about the previous sentence.")

2. **Input gate:** Decides what *new* information to add to the memory. ("This word is a name — I should remember it as the subject.")

3. **Output gate:** Decides what part of the memory to *output* as the hidden state for the current step. ("For predicting the next word, the subject and verb are relevant but the adjective is not.")

Each gate produces values between 0 and 1 (using sigmoid), acting as a dimmer switch: 0 = fully block, 1 = fully pass through.

**Why this fixes vanishing gradients:** The memory (called the **cell state**) flows through the network with only element-wise operations (no repeated matrix multiplication). This creates a "gradient highway" that allows error signals to propagate across many time steps without vanishing.

**In PyTorch:**

```python
lstm = nn.LSTM(input_size=10, hidden_size=32, batch_first=True)

x = torch.randn(1, 5, 10)
output, (final_hidden, final_cell) = lstm(x)

print(output.shape)       # (1, 5, 32) — output at each step
print(final_hidden.shape) # (1, 1, 32) — final hidden state
print(final_cell.shape)   # (1, 1, 32) — final cell state (the long-term memory)
```

The API is almost identical to a basic RNN, but the LSTM returns an additional `final_cell` — the long-term memory state.

### 6.5 GRUs — A Simpler Alternative

The **Gated Recurrent Unit (GRU)** is a simplified version of the LSTM that combines the forget and input gates into a single "update gate." It has fewer parameters and is faster to train, with performance that is often comparable to LSTMs.

In practice, both LSTMs and GRUs have been largely superseded by Transformers for most NLP tasks, but they remain relevant for:
- Resource-constrained environments (embedded systems, mobile).
- Streaming / real-time applications where you process one element at a time.
- Time series forecasting where sequences are not enormously long.

### 6.6 Sequence-to-X: What You Can Build

RNNs and LSTMs support several task patterns:

| Pattern | Description | Example |
|---------|-------------|---------|
| **Many-to-One** | Sequence input → single output | Sentiment analysis: sentence → positive/negative |
| **Many-to-Many** | Sequence input → sequence output | Machine translation: English sentence → French sentence |
| **One-to-Many** | Single input → sequence output | Image captioning: image → sentence |

For **many-to-one** tasks, you typically take the final hidden state and pass it through a dense layer. For **many-to-many** tasks, you use the output at every time step.

### 6.7 Why the World Moved to Transformers

RNNs and LSTMs have two fundamental bottlenecks:

1. **Sequential processing:** Each step depends on the previous step's output. You cannot parallelise across the sequence — step 5 must wait for step 4. This makes training slow on GPUs, which are designed for parallel computation.

2. **Long-range dependencies:** Even LSTMs struggle with sequences of thousands of tokens. The gates help, but information still degrades over very long distances.

Transformers (Sessions 7-8) solve both problems. Understanding RNNs and their limitations makes the Transformer architecture feel like an obvious next step rather than a mysterious leap.

---

## Additional Learning Resources

1. **[Colah's Blog — "Understanding LSTM Networks"](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)** — The single best explanation of LSTMs on the internet. Clear diagrams, step-by-step gate explanations. Read this first.

2. **[Andrej Karpathy — "The Unreasonable Effectiveness of Recurrent Neural Networks" (blog)](https://karpathy.github.io/2015/05/21/rnn-effectiveness/)** — A legendary blog post showing what character-level RNNs can learn: Shakespeare, Wikipedia, LaTeX, C code. Fascinating and accessible.

3. **[StatQuest — "Recurrent Neural Networks Clearly Explained" (YouTube, 16 min)](https://www.youtube.com/watch?v=AsNTP8Kwu80)** — Beginner-friendly video covering RNN basics with clear step-by-step visuals.

4. **[StatQuest — "Long Short-Term Memory (LSTM) Clearly Explained" (YouTube, 23 min)](https://www.youtube.com/watch?v=YCzL96nL7j0)** — The companion LSTM video. Explains each gate with animations.

5. **[Stanford CS231n — "Recurrent Neural Networks"](https://cs231n.github.io/rnn/)** — Course notes on RNN architectures, training, and applications.

6. **[PyTorch — "Sequence Models and LSTM" Tutorial](https://pytorch.org/tutorials/beginner/nlp/sequence_models_tutorial.html)** — Official PyTorch tutorial on building sequence models with LSTMs.

---

## Take-Home Exercises

> **Total estimated time: ~4 hours**

### Exercise 1: Sentiment Classification with an LSTM (1.5 hours)

Build a model that classifies movie reviews as positive or negative using the IMDB dataset:

```python
from torchtext.datasets import IMDB
# Or use: from datasets import load_dataset
# dataset = load_dataset("imdb")
```

**Architecture:**
1. An **embedding layer** that converts word indices to dense vectors (e.g., `nn.Embedding(vocab_size, 64)`).
2. An **LSTM layer** (`nn.LSTM(64, 128, batch_first=True)`).
3. Take the **final hidden state** and pass it through a dense layer → sigmoid for binary classification.

**Steps:**
1. Tokenise the reviews (you can use a simple whitespace tokeniser or `torchtext`'s built-in tokeniser). Limit vocabulary to the 10,000 most common words.
2. Pad/truncate all reviews to a fixed length (e.g., 200 words).
3. Train for 5 epochs with Adam (lr=0.001) and Binary Cross-Entropy loss.
4. Report test accuracy.

**Target:** 80%+ accuracy is a good result. 85%+ is excellent.

**Hint:** If data loading is tricky, the HuggingFace `datasets` library provides a simpler interface: `from datasets import load_dataset; ds = load_dataset("imdb")`.

**Deliverable:** Working code with training loss per epoch and final test accuracy.

### Exercise 2: Character-Level Text Generation (1.5 hours)

Train a character-level RNN or LSTM that generates text in the style of a training corpus:

1. **Pick a text source:** Download a plain text file (e.g., a Shakespeare play from Project Gutenberg, or any text file you like). Use at least 100KB of text.
2. **Prepare the data:** Create a character-to-index mapping. Create training sequences: for each position in the text, the input is a window of N characters (e.g., 50) and the target is the next character.
3. **Build the model:** Embedding → LSTM(128 hidden) → Dense(vocab_size). Use Cross-Entropy loss.
4. **Train** for 10-20 epochs.
5. **Generate text:** Start with a seed string (e.g., "To be or "), and repeatedly predict the next character, append it, and feed the new sequence back in. Generate 500 characters.

**Questions:**
1. Does the generated text start to resemble the training corpus in style?
2. How does the output quality change between epoch 1 and the final epoch?
3. Try both `nn.RNN` and `nn.LSTM`. Does the LSTM produce noticeably better text? Why might that be?

**Deliverable:** Code, sample generated text from early and late training, and answers.

### Exercise 3: RNN vs LSTM on Long Sequences (45 min)

Create a synthetic task that requires long-range memory:

1. **Task:** Generate sequences of 100 random digits (0-9). The label is the *first* digit of the sequence. The model must read the entire sequence and then recall what the first digit was.
2. Train a vanilla `nn.RNN` and an `nn.LSTM` on this task (same hidden size, same training settings).
3. Compare their accuracy after 20 epochs.

**Expected result:** The RNN should struggle significantly because it cannot carry the first digit's information through 100 steps. The LSTM should perform much better thanks to its cell state.

**Deliverable:** Accuracy comparison and a brief explanation of why the results differ.

### Bonus Exercise: Bidirectional LSTM (optional, 15 min)

Modify your sentiment classifier from Exercise 1 to use a **bidirectional LSTM**:

```python
lstm = nn.LSTM(64, 128, batch_first=True, bidirectional=True)
```

A bidirectional LSTM processes the sequence both forwards and backwards, then concatenates the hidden states. This gives each position context from both the past *and* the future.

Compare the test accuracy against the unidirectional version. Does it improve? Why would reading backwards help for sentiment analysis?

**Deliverable:** Accuracy comparison and a brief explanation.
