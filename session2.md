# Session 2: Activation Functions & Non-Linearity

## Overview

In Session 1, you saw that each layer in a network multiplies inputs by weights and adds a bias — a linear transformation. This session explains why that alone is useless for deep networks, and how **activation functions** fix the problem by introducing non-linearity. You will learn what the most common activations do, when to use each one, and how the choice of activation affects training in practice.

---

## Reading Material

### 2.1 The Problem: Why Linear Layers Alone Cannot Learn Complex Patterns

Imagine you stack 10 linear layers in a row with no activation functions between them. Each layer multiplies by a weight matrix and adds a bias. Mathematically, all of that collapses into a *single* multiplication and a *single* addition — one layer could produce the exact same output.

**Think of it this way:** no matter how many times you multiply a number by different constants and add offsets, the result is still a straight-line relationship with the original input. Stacking 100 layers without activations is no more powerful than 1 layer.

This is the **linear trap**, and it is the reason activation functions exist. By inserting a non-linear function between every pair of layers, each layer can bend and reshape the data in ways that a single linear transformation never could. Depth becomes meaningful because each layer builds *new* representations on top of the previous layer's non-linear output.

### 2.2 ReLU — The Default Choice

**ReLU (Rectified Linear Unit)** is the simplest and most widely used activation function:

- If the input is positive, pass it through unchanged.
- If the input is negative, output zero.

```
ReLU(x) = max(0, x)
```

**Why everyone uses it:**
- Extremely cheap to compute — it is just a comparison.
- Trains fast — gradients flow well through positive values (no "squishing" effect).
- Creates **sparse activations** — many neurons output exactly zero, which acts as a natural form of simplification.

**The one catch — "dying neurons":** If a neuron's weights shift such that it always receives negative input, it will always output zero and never recover (its gradient is zero, so it stops learning). This is more of a concern with high learning rates. Variants like **Leaky ReLU** address this by allowing a tiny negative output instead of hard zero.

**When to use it:** ReLU is the default activation for hidden layers in most networks. If you are not sure what to pick, start with ReLU.

### 2.3 GELU — The Transformer Favourite

**GELU (Gaussian Error Linear Unit)** is a smoother version of ReLU. Instead of a hard cutoff at zero, it smoothly transitions between blocking and passing values.

The intuition: GELU multiplies each input by the probability that it would be considered "large" under a normal distribution. Large positive values pass through nearly unchanged. Values near zero are partially dampened. Large negative values are almost zeroed out.

**Why it matters:** GELU is the default activation in GPT, BERT, and most modern Transformer models. Its smoothness gives slightly better gradient flow compared to ReLU's sharp corner at zero. In practice, the difference is small for simple networks but adds up in very deep architectures.

**When to use it:** If you are building or fine-tuning a Transformer-based model, use GELU. For simpler networks, ReLU is fine.

### 2.4 Sigmoid — The Probability Squisher

Sigmoid takes any number and squishes it into the range (0, 1):

- Large positive inputs → output close to 1.
- Large negative inputs → output close to 0.
- Input of 0 → output of 0.5.

**Where you will encounter it:**
- **Binary classification output layers** — when the network needs to output a probability (e.g., "70% chance this is spam").
- **Gating mechanisms** — in LSTMs and similar architectures (Session 6), sigmoid controls how much information flows through a gate (0 = fully closed, 1 = fully open).

**Why it is NOT used in hidden layers anymore:** For extreme inputs (very positive or very negative), the sigmoid output barely changes — it "saturates." This means the gradient becomes near-zero, making it very hard for the network to learn through those neurons. This is the **vanishing gradient problem**, and it plagued early deep networks before ReLU became standard.

### 2.5 Tanh — Sigmoid's Centred Cousin

Tanh behaves like sigmoid but outputs values between -1 and 1 instead of 0 and 1. This "zero-centred" output is generally better for training dynamics because gradients do not get biased in one direction.

**Where you will encounter it:** LSTM and GRU hidden state computations, and occasionally in specialised architectures. Like sigmoid, tanh still suffers from vanishing gradients at the extremes, so it is not commonly used in hidden layers of modern feedforward networks.

### 2.6 Softmax — Turning Scores into Probabilities

Softmax is different from the other activations — it operates on an entire vector of numbers at once, not on individual values.

Given raw output scores (called **logits**) from the final layer, Softmax converts them into a **probability distribution**: all values become positive and they sum to exactly 1.0.

**Example:**

```
Raw logits:    [2.0, 1.0, 0.1]
After Softmax: [0.659, 0.242, 0.099]   ← sums to 1.0
```

The largest logit gets the highest probability, but Softmax also amplifies the differences — it makes the model more "decisive."

**Temperature:** LLMs use a parameter called "temperature" to control how decisive Softmax is:
- **Low temperature** (e.g., 0.1) → the highest-scoring option dominates, making output very predictable.
- **High temperature** (e.g., 2.0) → probabilities are more spread out, making output more creative/random.

This is exactly the "temperature" slider you see in ChatGPT and similar tools.

**When to use it:** Softmax is almost always the final activation for **multi-class classification** problems (e.g., "which of 10 digits is this?" or "which of 1000 objects is in this image?").

### 2.7 Quick Reference: Which Activation Where?

| Activation | What It Does | Where to Use It |
|-----------|-------------|-----------------|
| **ReLU** | Passes positive values, blocks negative | Hidden layers (default) |
| **GELU** | Smooth version of ReLU | Hidden layers in Transformers |
| **Sigmoid** | Squishes to (0, 1) | Binary classification output, gates |
| **Tanh** | Squishes to (-1, 1) | RNN/LSTM internals |
| **Softmax** | Converts logits to probability distribution | Multi-class classification output |

**The practical rule:** Use ReLU (or GELU for Transformers) in hidden layers. Use Sigmoid for binary output. Use Softmax for multi-class output. You can get very far with just these defaults.

---

## Additional Learning Resources

1. **[3Blue1Brown — "But what is a neural network?" (8:30–12:00 timestamp)](https://www.youtube.com/watch?v=aircAruvnKk&t=510s)** — Visual explanation of why non-linearity is essential, using concrete examples.

2. **[Stanford CS231n — "Activation Functions"](https://cs231n.github.io/neural-networks-1/#actfun)** — Concise reference covering all major activations with practical guidance on when to use each.

3. **[StatQuest — "ReLU, Pair and Simply Explained" (YouTube, 8 min)](https://www.youtube.com/watch?v=68BZ5f7P94Q)** — Beginner-friendly walkthrough of ReLU and why it replaced sigmoid.

4. **[StatQuest — "Softmax" (YouTube, 11 min)](https://www.youtube.com/watch?v=KpKog-L9veg)** — Step-by-step explanation of Softmax with clear visuals.

5. **[Machine Learning Mastery — "A Gentle Introduction to ReLU"](https://machinelearningmastery.com/rectified-linear-activation-function-for-deep-learning-neural-networks/)** — Practical guide to ReLU and its variants with Python examples.

6. **[Distill.pub — Interactive Activation Function Explorer](https://distill.pub/)** — Browse Distill's interactive articles for visual, intuition-first explanations of ML concepts.

---

## Take-Home Exercises

> **Total estimated time: ~3.5 hours**

### Exercise 1: See the Linear Trap in Action (45 min)

Prove to yourself that stacking linear layers without activations is pointless:

1. Using PyTorch, create a "deep" model with 5 `nn.Linear` layers (no activations between them): input 10 → 8 → 6 → 6 → 4 → 2.
2. Create a "shallow" model with a single `nn.Linear` layer: input 10 → 2.
3. Feed the same random input into the deep model and record the output.
4. Now, manually compute the product of all 5 weight matrices from the deep model (extract them with `model[i].weight.data`). Set the shallow model's weight to this combined matrix and its bias to the correct combined bias.
5. Feed the same input into the shallow model. **Verify the outputs match.**
6. Now, insert `nn.ReLU()` between each linear layer in the deep model and repeat. Do the outputs still match? Why not?

**Deliverable:** Code showing matching outputs (without activation) and different outputs (with activation), with a brief explanation of why.

### Exercise 2: Activation Function Swap Experiment (1.5 hours)

Using the MNIST digit classification network from Session 1's exercises (or build a fresh one: 784 → 128 → 64 → 10):

1. Train the network 4 times, each time with a different activation in the hidden layers: **ReLU**, **Sigmoid**, **Tanh**, and **GELU**.
2. Use identical settings for all runs: same random seed, `Adam` optimiser, learning rate 0.001, 5 epochs.
3. Record the training loss at each epoch and the final test accuracy for each run.
4. Plot all 4 loss curves on the same chart.
5. Create a table with the final test accuracy for each activation.

**Questions to answer:**
1. Which activation achieves the highest accuracy? By how much?
2. Does Sigmoid train noticeably slower (higher loss in early epochs)? If so, why might that be?
3. Is there a meaningful difference between ReLU and GELU on this task?

**Deliverable:** A notebook with loss curve chart, accuracy table, and written answers.

### Exercise 3: Explore Softmax Temperature (45 min)

Build intuition for how temperature affects Softmax — this is directly relevant to understanding how LLMs generate text.

1. Write a function that takes a list of logits and a temperature value, and returns the Softmax probabilities.
2. Using the logits `[2.0, 1.0, 0.5, 0.1]` (imagine 4 candidate next-words), compute and print the probabilities for temperatures: `0.1`, `0.5`, `1.0`, `2.0`, and `5.0`.
3. Plot the results as a grouped bar chart (one group per temperature).
4. Simulate "sampling" from each distribution 1000 times using `np.random.choice` with the computed probabilities. Show the frequency histogram for `T=0.1` vs `T=5.0`.

**Questions to answer:**
1. At very low temperature, what happens to the probability distribution? How would this affect text generation?
2. At very high temperature, what happens? What kind of text would this produce?
3. Why is `T=1.0` considered the "neutral" default?

**Deliverable:** Code with probability printouts, bar chart, histograms, and written answers.

### Bonus Exercise: Visualise What Activations Do to Data (optional, 30 min)

1. Generate a 2D dataset using `sklearn.datasets.make_moons(n_samples=300, noise=0.2)`.
2. Pass the data through a single `nn.Linear(2, 2)` layer with random weights. Plot the transformed points (colour by class).
3. Now apply ReLU to the transformed output. Plot again.
4. Apply Sigmoid instead. Plot again.

Observe how each activation reshapes the data in the 2D plane. The linear layer rotates and stretches. ReLU folds negative regions to zero. Sigmoid squishes everything into a box. This is exactly what happens at each layer in a real network.

**Deliverable:** Three scatter plots (linear only, linear+ReLU, linear+Sigmoid) with brief observations.
