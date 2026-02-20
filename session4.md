# Session 4: Backpropagation & Training Dynamics

## Overview

Session 3 introduced the idea of gradient descent — nudging weights in the direction that reduces the loss. But *how* does the network figure out the gradient for each of the thousands (or billions) of weights? The answer is **backpropagation**, an efficient algorithm that propagates the error signal backward through the network, layer by layer. This session also covers the practical dynamics of training: why models overfit, and the techniques (dropout, regularisation, batch normalisation) used to keep them in check.

---

## Reading Material

### 4.1 Backpropagation — How Blame Gets Distributed

After the forward pass produces a prediction and the loss function scores it, the network needs to figure out: *for each weight, how much did it contribute to the error?*

**The analogy:** Imagine a relay race where the team finishes with a bad time. The coach watches the replay and figures out which runner lost the most time on their leg. Then each runner adjusts their technique proportionally. That is backpropagation — it figures out how much each weight (runner) is responsible for the loss (bad time) and adjusts accordingly.

**How it works in practice:**

1. The **forward pass** happens: data flows through the network, and every intermediate result is saved.
2. The **loss** is computed at the output.
3. Starting from the loss, the algorithm works **backward** through each layer, computing how much the loss would change if each weight changed slightly. This is the gradient.
4. The key mathematical tool is the **chain rule** from calculus — it lets you compute the gradient of a composite function (like a neural network) by multiplying the gradients of each step together.

**The good news for practitioners:** You almost never compute backpropagation by hand. PyTorch (and TensorFlow) do it automatically. When you call `loss.backward()`, the framework walks backward through every operation recorded during the forward pass and computes all the gradients. When you then call `optimiser.step()`, those gradients are used to update the weights.

```python
output = model(x)                   # forward pass
loss = criterion(output, labels)    # compute loss
loss.backward()                     # backpropagation (computes all gradients)
optimiser.step()                    # update weights using the gradients
optimiser.zero_grad()               # reset gradients for next iteration
```

Those five lines are the complete training step for any neural network in PyTorch.

### 4.2 Why Understanding Backprop Matters (Even If You Don't Implement It)

Even though frameworks handle the mechanics, understanding backpropagation helps you diagnose real problems:

- **Vanishing gradients:** If the gradients become extremely small as they propagate backward (common with sigmoid/tanh in deep networks), the early layers barely learn. Symptom: the loss plateaus early and the model performs poorly despite having enough capacity.

- **Exploding gradients:** If gradients become extremely large, weight updates are massive and chaotic. Symptom: the loss spikes to NaN or infinity. Common fix: **gradient clipping** — cap the gradient magnitude to a maximum value.

- **Dead neurons:** With ReLU, if a neuron always outputs zero, its gradient is always zero and it never recovers. Symptom: a portion of your neurons contribute nothing.

Understanding these issues is the difference between "training does not work" and "I know the gradients are vanishing because I used sigmoid in a 20-layer network."

### 4.3 Overfitting — When the Model Memorises Instead of Learns

A neural network with enough parameters can memorise the training data perfectly — it achieves near-zero training loss by learning the specific quirks and noise of the training set rather than the underlying patterns. This is **overfitting**.

**How to spot it:** The training loss keeps decreasing, but the **validation loss** (loss on data the model has not seen during training) starts increasing. The model performs well on training data and poorly on new data.

**Analogy:** A student who memorises every answer in the practice exam but cannot solve a new problem they have not seen before.

**The train/validation/test split:**
- **Training set** (~70-80%): The model learns from this.
- **Validation set** (~10-15%): Used during training to check if the model generalises. This is your "early warning system" for overfitting.
- **Test set** (~10-15%): Touched only once at the very end to report final performance.

### 4.4 Regularisation — Keeping the Model Honest

Regularisation is a collection of techniques that prevent overfitting by adding constraints that discourage the model from memorising.

**Dropout:**

During training, dropout randomly "turns off" a fraction of neurons in each layer on every forward pass (typically 20-50%). This means the network cannot rely on any single neuron too heavily — it is forced to learn redundant representations that are more robust.

At inference time (when making predictions), all neurons are active, but their outputs are scaled to compensate.

```python
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Dropout(0.3),        # randomly zero out 30% of neurons during training
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 10),
)
```

**Intuition:** Dropout is like training an ensemble of different sub-networks (each with a random subset of neurons) and averaging them at test time.

**Weight Decay (L2 Regularisation):**

Weight decay adds a penalty to the loss that grows with the magnitude of the weights. This discourages the model from assigning extremely large weights to any feature, which tends to reduce overfitting.

In PyTorch, weight decay is just a parameter on the optimiser:

```python
optimiser = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
```

**Early Stopping:**

The simplest regularisation: monitor the validation loss during training and stop when it starts increasing. Save the model weights from the epoch with the best validation loss.

### 4.5 Batch Normalisation

**Batch Normalisation (BatchNorm)** normalises the output of each layer across the current mini-batch, keeping activations centred around zero with a consistent spread.

**Why it helps:**
- Stabilises training — the inputs to each layer do not shift wildly as earlier layers update.
- Allows higher learning rates (because activations are better behaved).
- Has a mild regularising effect (the batch statistics introduce noise).

```python
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.BatchNorm1d(256),    # normalise the 256 outputs
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Linear(128, 10),
)
```

BatchNorm is placed *after* the linear layer and *before* the activation. It is extremely common in CNNs (Session 5) and remains a standard tool in many architectures.

### 4.6 The Complete Training Recipe

Putting everything from Sessions 1-4 together, here is the standard training workflow:

1. **Prepare data:** Split into train/validation/test. Create DataLoaders with batching and shuffling.
2. **Define model:** Choose architecture (layers, activations, dropout, batchnorm).
3. **Choose loss function:** CrossEntropy for classification, MSE for regression.
4. **Choose optimiser:** Adam with lr=0.001 is a strong default.
5. **Training loop:**
   - For each epoch, for each batch: forward pass → loss → backward → step → zero grad.
   - After each epoch: evaluate on validation set.
   - If validation loss stops improving: stop training.
6. **Evaluate:** Run on the held-out test set once and report final metrics.

---

## Additional Learning Resources

1. **[3Blue1Brown — "Backpropagation, what is it really doing?" (13 min)](https://www.youtube.com/watch?v=Ilg3gGewQ5U)** — Excellent visual intuition for how the error signal flows backward through the network.

2. **[3Blue1Brown — "Backpropagation calculus" (10 min)](https://www.youtube.com/watch?v=tIeHLnjs5U8)** — The companion video that goes one level deeper into the chain rule. Watch this if you want more detail on the math.

3. **[Andrej Karpathy — "The spelled-out intro to neural networks and backpropagation: building micrograd" (YouTube, 2.5 hrs)](https://www.youtube.com/watch?v=VMj-3S1tku0)** — A legendary walkthrough where Karpathy builds an entire autograd engine from scratch. Long but transformative if you have the time.

4. **[Andrej Karpathy — "A Recipe for Training Neural Networks" (blog)](https://karpathy.github.io/2019/04/25/recipe/)** — Practical, experience-driven guide to diagnosing and fixing training issues. Bookmark this.

5. **[Stanford CS231n — "Backpropagation, Intuitions"](https://cs231n.github.io/optimization-2/)** — Course notes on backpropagation with computational graph examples and practical tips.

6. **[Papers With Code — "Regularization" Overview](https://paperswithcode.com/methods/category/regularization)** — Browse the most common regularisation techniques and see which papers introduced them.

---

## Take-Home Exercises

> **Total estimated time: ~3.5 hours**

### Exercise 1: The Complete Training Pipeline (1 hour)

Build a polished, end-to-end training pipeline for MNIST with all the best practices from Sessions 1-4:

```python
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 10),
)
```

1. Use `nn.CrossEntropyLoss`, `torch.optim.Adam(lr=0.001, weight_decay=1e-4)`.
2. Train for 15 epochs, recording both **training loss** and **validation loss** each epoch (use the test set as validation for simplicity).
3. Plot training loss and validation loss on the same chart.
4. Implement **early stopping**: save the model weights whenever validation loss improves. After training, load the best weights and report final test accuracy.

**Target:** 98%+ test accuracy.

**Deliverable:** Code with dual loss curve plot and final accuracy.

### Exercise 2: See Overfitting Happen (1 hour)

Deliberately create an overfitting scenario and then fix it:

1. **Create a small dataset:** From the full MNIST training set (60,000 images), use only the first **500** images for training. Keep the full test set.
2. **Train an overfit-prone model:** Use a large network (784 → 512 → 512 → 10) with NO dropout and NO weight decay. Train for 50 epochs.
3. Plot training loss and test loss on the same chart. You should see the classic overfitting pattern: training loss drops, test loss drops initially then rises.
4. Record the test accuracy.
5. **Now fix it:** Add Dropout(0.5) after each hidden layer and weight_decay=1e-3. Train again for 50 epochs.
6. Plot the new training/test loss curves. Compare the test accuracy.

**Questions:**
1. By how many epochs does overfitting become visible in the first run?
2. How much does regularisation improve test accuracy when training data is scarce?
3. Does the regularised model still overfit eventually, or does it plateau?

**Deliverable:** Two sets of loss curves (before/after regularisation), accuracy comparison, and answers.

### Exercise 3: Dropout — Observe the Effect (1 hour)

Investigate how dropout rate affects performance:

1. Using the small training set from Exercise 2 (500 samples), train models with dropout rates: `0.0`, `0.1`, `0.3`, `0.5`, and `0.8`.
2. Use the same architecture and settings for all runs (784 → 256 → 128 → 10, Adam lr=0.001, 30 epochs).
3. Record training accuracy and test accuracy for each dropout rate.
4. Plot both as line charts (x-axis: dropout rate, y-axis: accuracy).

**Questions:**
1. What happens to training accuracy as dropout increases?
2. What dropout rate gives the best test accuracy?
3. At dropout 0.8, what happens and why?

**Deliverable:** Accuracy chart and written answers.

### Bonus Exercise: Watch Gradients Flow (optional, 30 min)

After training a model, inspect the gradient magnitudes at each layer to check for vanishing or exploding gradients:

1. Train a 5-layer model (784 → 256 → 128 → 64 → 32 → 10) with ReLU for 1 epoch.
2. After a single backward pass, loop through the model's named parameters and print the mean absolute gradient for each weight matrix: `param.grad.abs().mean()`.
3. Do the gradient magnitudes stay roughly similar across layers, or do they shrink/grow?
4. Repeat with Sigmoid instead of ReLU. Do the gradient magnitudes behave differently?

**Deliverable:** Gradient magnitude printouts for both activations and a brief explanation of what you observe.
