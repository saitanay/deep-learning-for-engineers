# Session 3: The Engine of Learning — Loss & Gradient Descent

## Overview

Sessions 1 and 2 covered how data flows *forward* through a network. This session answers the next question: **how does the network learn?** The answer is a feedback loop with three steps — measure how wrong the predictions are (the loss), figure out which direction to adjust each parameter (the gradient), and nudge the parameters in that direction (gradient descent). This loop runs millions of times during training. Understanding it gives you intuition for why training sometimes fails, why hyperparameters matter, and what optimisers like Adam actually do.

---

## Reading Material

### 3.1 Loss Functions — Measuring "How Wrong"

After the network makes a prediction, you need a way to score how far off it is from the correct answer. That score is called the **loss** (also called cost or objective). Training a neural network is simply the process of minimising this number.

Different tasks use different loss functions:

**For regression** (predicting a continuous number, like a house price): **Mean Squared Error (MSE)** — take the difference between each prediction and the true value, square it, and average across all samples. Squaring has a practical effect: large errors are penalised much more than small ones. An error of 10 costs 100, while an error of 2 costs only 4.

**For binary classification** (yes/no, spam/not-spam): **Binary Cross-Entropy** — measures how well the predicted probability matches the true label. The key property is that it *heavily* punishes confident wrong answers. If the model says "99% spam" and it is actually not spam, the loss is enormous. If the model says "51% spam" and it is wrong, the loss is much lower. This forces the model to be well-calibrated, not just correct.

**For multi-class classification** (which of N categories?): **Cross-Entropy Loss** — works with Softmax output. It looks at the probability the model assigned to the *correct* class and penalises based on how low that probability is. If the model gives 90% to the right answer, the loss is small. If it gives 1% to the right answer, the loss is very high.

**Practical takeaway:** You rarely need to choose manually — PyTorch's `nn.CrossEntropyLoss` handles multi-class (and accepts raw logits, applying Softmax internally), and `nn.MSELoss` handles regression. Just match the loss to your task type.

### 3.2 Gradient Descent — Finding the Right Weights

With a loss function telling us how wrong we are, the question becomes: *how do we adjust the weights to reduce the loss?*

**The intuition:** Imagine you are standing on a hilly landscape, blindfolded, and you want to find the lowest valley. At each step, you feel the slope of the ground under your feet. If the ground slopes downward to the left, you step left. You repeat this until you can not go any lower.

This is gradient descent. The "landscape" is the loss function plotted over all possible weight values. The "slope" is the **gradient** — it tells you, for each weight, whether increasing that weight would make the loss go up or down, and by how much.

The update rule is simple:

```
new_weight = old_weight - learning_rate × gradient
```

If the gradient says "increasing this weight raises the loss," we decrease it. If it says "increasing this weight lowers the loss," we increase it. The **learning rate** controls how big each step is.

### 3.3 The Learning Rate — The Most Important Knob

The learning rate is arguably the single most impactful setting in deep learning training.

- **Too large:** The weights overshoot the minimum on every step, bouncing back and forth. The loss oscillates wildly or explodes to infinity. Training fails.
- **Too small:** Each step is tiny. The network will *eventually* learn, but it might take 100x longer than necessary, and it might get stuck in a mediocre solution.
- **Just right:** The loss decreases steadily, converging to a good solution in a reasonable time.

**Typical starting points:**
- For SGD: 0.01 to 0.1
- For Adam: 0.001 (this is the default and works well in many cases)

In practice, many teams use **learning rate schedules** that change the rate during training — starting with a larger rate for fast initial progress and gradually reducing it for fine-grained convergence. The "warmup + cosine decay" schedule is especially common for training Transformers.

### 3.4 Batches: Not Everything at Once

Computing the gradient over the entire training dataset for every single weight update would be extremely slow (imagine millions of images). Instead, training uses **mini-batches**:

1. Shuffle the training data.
2. Grab a small batch (typically 32, 64, or 128 samples).
3. Compute the forward pass and loss on just that batch.
4. Compute the gradient and update weights.
5. Grab the next batch. Repeat.
6. One pass through the entire dataset is called an **epoch**.

The gradient from a small batch is noisier than the gradient from the full dataset, but this noise is actually *useful* — it helps the optimisation escape shallow local minima and find better solutions. This approach is called **mini-batch stochastic gradient descent (SGD)**.

### 3.5 Optimisers: Smarter Than Plain SGD

Plain SGD with a fixed learning rate has known weaknesses: it oscillates in steep directions and makes slow progress in flat directions. Modern **optimisers** address this:

**SGD with Momentum:** Instead of only looking at the current gradient, momentum accumulates a "velocity" from past gradients. Think of a ball rolling downhill — it builds up speed in consistent directions and smooths out the side-to-side oscillation.

**Adam (Adaptive Moment Estimation):** The most popular optimiser. Adam adapts the learning rate *individually for each weight* based on how that weight's gradient has been behaving. Weights with consistently large gradients get smaller effective learning rates (preventing overshooting), while weights with small gradients get larger effective learning rates (preventing stagnation).

**When to use what:**
- **Adam** is the safe default for most tasks. Use `torch.optim.Adam(model.parameters(), lr=0.001)`.
- **SGD with momentum** is often used for CNNs and can outperform Adam with careful tuning, but requires more hyperparameter work.
- **AdamW** (Adam with decoupled weight decay) is the standard for Transformer training.

### 3.6 How to Tell If Training Is Working

In practice, you monitor training by plotting the **loss curve** — the loss value at each epoch or batch.

**Healthy training looks like:** Loss starts high, drops quickly at first, then gradually levels off.

**Warning signs:**
- **Loss is flat from the start:** Learning rate might be too small, or the model might not have enough capacity.
- **Loss oscillates wildly:** Learning rate is too high.
- **Loss decreases on training data but increases on validation data:** Overfitting — the model is memorising the training examples instead of learning general patterns (addressed in Session 4).
- **Loss goes to NaN or infinity:** Learning rate is far too high, or there is a bug in data preprocessing.

---

## Additional Learning Resources

1. **[3Blue1Brown — "Gradient descent, how neural networks learn" (21 min)](https://www.youtube.com/watch?v=IHZwWFHWa-w)** — Beautiful visual explanation of the loss landscape and how gradient descent navigates it.

2. **[Distill.pub — "Why Momentum Really Works"](https://distill.pub/2017/momentum/)** — Interactive, visual article explaining momentum optimisation. One of the best pieces of ML writing on the web.

3. **[Stanford CS231n — "Optimization"](https://cs231n.github.io/optimization-1/)** — Course notes covering gradient descent, learning rate, and SGD variants with clear examples.

4. **[Andrej Karpathy — "A Recipe for Training Neural Networks" (blog)](https://karpathy.github.io/2019/04/25/recipe/)** — Practical, experience-driven guide to common training pitfalls and how to diagnose them. Essential reading.

5. **[Sebastian Ruder — "An Overview of Gradient Descent Optimization Algorithms"](https://ruder.io/optimizing-gradient-descent/)** — Comprehensive comparison of SGD, Momentum, Adam, and other optimisers with visual diagrams.

6. **[Andrew Ng — Gradient Descent Explained (YouTube, 12 min)](https://www.youtube.com/watch?v=uJryes5Vk1o)** — Clear, slow-paced walkthrough of gradient descent mechanics.

---

## Take-Home Exercises

> **Total estimated time: ~3.5 hours**

### Exercise 1: Watch the Loss Curve (45 min)

Using your MNIST network from Session 1 (or rebuild: 784 → 128 ReLU → 64 ReLU → 10):

1. Train for 10 epochs with Adam (lr=0.001). Record the training loss at each epoch.
2. Also evaluate accuracy on the test set after each epoch.
3. Plot two charts: (a) Training loss vs. epoch, and (b) Test accuracy vs. epoch.
4. At what epoch does the loss mostly stop decreasing? At what epoch does accuracy mostly plateau?

**Deliverable:** Two plots and a brief comment on when the model "converges."

### Exercise 2: Learning Rate Exploration (1 hour)

Train the same MNIST network 5 times, each time with a different learning rate: `0.1`, `0.01`, `0.001`, `0.0001`, `0.00001`. Use Adam for all runs, 5 epochs each.

1. Plot all 5 training loss curves on the same chart (use different colours and a legend).
2. Create a table of final test accuracy for each learning rate.

**Questions to answer:**
1. Which learning rate(s) cause training to fail or perform poorly? What does the loss curve look like?
2. Which learning rate gives the best result?
3. Is there a big difference between 0.001 and 0.0001, or do they both work reasonably well?
4. Based on this experiment, what range of learning rates would you consider "safe" for Adam on this task?

**Deliverable:** Loss curve chart, accuracy table, and written answers.

### Exercise 3: Optimiser Showdown (1 hour)

Compare three optimisers on the same MNIST task with a fixed learning rate of 0.01 and 10 epochs:

1. `torch.optim.SGD(model.parameters(), lr=0.01)` — plain SGD.
2. `torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)` — SGD with momentum.
3. `torch.optim.Adam(model.parameters(), lr=0.01)` — Adam.

**Important:** Reinitialise the model from scratch for each run (so they all start from the same random point).

Plot the three loss curves and record the final test accuracy for each.

**Questions to answer:**
1. Which optimiser reaches the lowest loss fastest?
2. Does plain SGD struggle compared to the other two? If so, what behaviour do you see in its loss curve?
3. Based on this experiment, why do you think Adam is the most commonly recommended default?

**Deliverable:** Loss curves, accuracy comparison, and written answers.

### Bonus Exercise: Visualise Gradient Descent on a Simple Surface (optional, 45 min)

This exercise builds geometric intuition for what gradient descent is doing:

1. Define a simple 2D function: `f(x, y) = x² + 3y²`.
2. Plot its contour map using `matplotlib.pyplot.contour`.
3. Starting from point `(4.0, 3.0)`, run gradient descent with learning rate 0.1 for 30 steps. The gradient is `[2x, 6y]` — compute each step manually.
4. Overlay the path on the contour plot as connected points.
5. Repeat with learning rate 0.01 (too slow) and 0.35 (too fast). Use different colours.

Observe how the "too fast" path oscillates and the "too slow" path barely moves. This is exactly what happens to neural network weights in 100,000 dimensions — you just cannot visualise it.

**Deliverable:** A contour plot with three gradient descent paths and a brief written observation.
