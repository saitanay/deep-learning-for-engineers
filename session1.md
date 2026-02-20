# Session 1: The Anatomy of a Neural Network

## Overview

This session strips away the abstraction and examines what a neural network actually *is* at the engineering level. You will understand the core building blocks — neurons, weights, tensors, and layers — and see how they fit together into a system that learns from data. Think of this as going from "I call an API and get a prediction" to "I know what is happening inside that API."

---

## Reading Material

### 1.1 From Code to Computational Graphs

As software engineers, you build systems with control flow: `if/else` branches, loops, function calls. Neural networks work differently. There are no conditionals deciding what to compute — instead, every input flows through the same fixed pipeline of mathematical operations.

This pipeline is called a **computational graph**: a directed graph where nodes are operations (multiply, add, apply a function) and edges carry data between them. The "intelligence" is not in the structure of the graph — it is in the **numbers** (weights and biases) that sit inside each operation. Those numbers are learned from data during training.

Here is the key mindset shift:

| Traditional Software | Neural Network |
|---|---|
| You write the logic by hand | The logic is learned from data |
| Decisions are discrete (if/else) | Transformations are continuous (numbers in, numbers out) |
| You debug with breakpoints | You debug by inspecting loss curves and outputs |
| Behaviour changes when you edit code | Behaviour changes when you retrain on different data |

A neural network is, at its core, a configurable function: you feed in numbers, they get multiplied and added and squished through operations, and numbers come out the other side. Training is the process of finding the right configuration (the right weights) so that the output numbers match what you want.

### 1.2 The Artificial Neuron

The smallest building block is a single **neuron**. It does three things:

1. **Takes inputs** — a list of numbers (e.g., features of a data point).
2. **Multiplies each input by a weight** — weights control how much each input matters. A large positive weight means "this input is important and contributes positively." A negative weight means "this input pushes the result in the opposite direction."
3. **Adds a bias and applies an activation function** — the bias is an offset (like a y-intercept), and the activation function introduces non-linearity (more on that in Session 2).

**Analogy:** Think of a neuron like a tiny voting system. Each input casts a weighted vote. The weights determine how influential each voter is. The bias sets a baseline. The activation function decides whether the combined vote is strong enough to "fire."

**Concrete example — spam detection:**

Imagine a neuron that takes three features about an email: `contains_link`, `from_known_sender`, and `has_urgency_words` (each a number between 0 and 1).

```python
import numpy as np

inputs  = np.array([0.9, 0.1, 0.7])    # contains_link=high, known_sender=low, urgency=high
weights = np.array([0.6, -0.8, 0.5])   # links matter, known sender reduces spam score, urgency matters
bias    = -0.3

score = np.dot(inputs, weights) + bias  # weighted sum + bias = 0.51
```

The weight of `-0.8` on `from_known_sender` means that feature *reduces* the spam score. The neuron has learned that emails from known senders are less likely to be spam. The final score (0.51) gets passed through an activation function to produce the output.

### 1.3 Tensors — The Data Containers

Every piece of data flowing through a neural network lives in a **tensor**. If you already know NumPy arrays, you already know tensors — they are essentially the same thing: multi-dimensional arrays of numbers.

| What | Shape | Real-World Example |
|------|-------|--------------------|
| Scalar | `()` | A single loss value: `0.342` |
| Vector | `(3,)` | An RGB pixel: `[0.2, 0.8, 0.1]` |
| Matrix | `(28, 28)` | A grayscale image (28x28 pixels) |
| 3D Tensor | `(32, 28, 28)` | A batch of 32 grayscale images |
| 4D Tensor | `(32, 3, 224, 224)` | A batch of 32 colour images (3 channels, 224x224) |

The reason everything is a tensor is performance: GPUs are optimised for operating on large blocks of numbers in parallel. Instead of processing one image at a time, you stack 32 images into a single tensor and process them all at once.

In PyTorch, tensors also track extra information needed for training — like which device (CPU/GPU) they live on and whether the framework should record operations on them for later gradient computation.

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0])                # a vector
W = torch.tensor([[0.1, 0.2, 0.3],
                   [0.4, 0.5, 0.6]])               # a matrix (2 rows, 3 columns)
b = torch.tensor([0.01, 0.02])                     # a bias vector

output = W @ x + b                                  # matrix multiply + bias
print(output)                                        # tensor([1.41, 3.22])
print(output.shape)                                  # torch.Size([2])
```

The `@` operator is matrix multiplication — the workhorse operation of neural networks. Every layer in a network is essentially one matrix multiplication followed by adding a bias and applying an activation.

### 1.4 Multi-Layer Perceptrons (MLPs)

A single neuron can only draw a straight line through the data (a linear boundary). To learn complex patterns, we **stack neurons into layers**, creating a **Multi-Layer Perceptron (MLP)**.

An MLP has:
- **Input layer** — your raw data (not really a computation, just the starting point).
- **Hidden layers** — one or more layers where each neuron connects to *every* neuron in the previous layer (called "fully connected" or "dense" layers). This is where patterns are extracted.
- **Output layer** — produces the final result (a prediction, a class probability, etc.).

**How data flows through (the "forward pass"):**

Each layer takes the output of the previous layer, multiplies it by its own weight matrix, adds its bias, and applies an activation function. Then it passes the result to the next layer. That is the entire computation.

**Why depth matters:** The key insight is that each layer builds on the representations learned by the previous layer. The first layer might detect simple patterns. The second layer combines those into more complex features. The third layer combines *those* into even higher-level concepts. This hierarchical feature learning is what makes deep networks powerful.

**Example in PyTorch:**

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 128),    # input: 784 features → 128 neurons
    nn.ReLU(),               # activation function
    nn.Linear(128, 64),     # 128 → 64 neurons
    nn.ReLU(),
    nn.Linear(64, 10),      # 64 → 10 output classes
)

fake_image = torch.randn(1, 784)    # one flattened 28x28 image
prediction = model(fake_image)       # forward pass through all layers
print(prediction.shape)              # torch.Size([1, 10]) — scores for 10 classes
```

This 3-layer network has about 109,000 learnable parameters (weights and biases). Every single one of those numbers is adjusted during training to make the predictions more accurate.

### 1.5 Putting It Together — The Big Picture

Here is the mental model for everything that follows in this course:

1. **Data** comes in as tensors.
2. The data flows **forward** through layers (matrix multiply → add bias → activate), each layer transforming the representation.
3. The network's output is compared to the correct answer using a **loss function** (Session 3).
4. The loss signal is propagated **backward** through the network to figure out how each weight contributed to the error (Session 4).
5. Each weight is nudged slightly in the direction that reduces the error.
6. Repeat millions of times.

That loop — forward pass, compute loss, backward pass, update weights — is the entire training process.

---

## Additional Learning Resources

1. **[3Blue1Brown — "But what is a neural network?" (19 min)](https://www.youtube.com/watch?v=aircAruvnKk)** — The single best visual introduction to neurons, layers, and how they work together. Start here if you watch nothing else.

2. **[3Blue1Brown — "Gradient descent, how neural networks learn" (21 min)](https://www.youtube.com/watch?v=IHZwWFHWa-w)** — Continues from the video above into how the network updates its weights. Sets up Sessions 3 and 4.

3. **[Jay Alammar — "A Visual and Interactive Guide to the Basics of Neural Networks"](https://jalammar.github.io/visual-interactive-guide-basic-neural-network/)** — An interactive blog post where you can drag sliders to change weights and see predictions update in real time.

4. **[PyTorch — "Tensors" Official Tutorial](https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)** — Hands-on tutorial on creating and manipulating tensors in PyTorch, including GPU operations.

5. **[Michael Nielsen — "Neural Networks and Deep Learning", Chapter 1](http://neuralnetworksanddeeplearning.com/chap1.html)** — Free online textbook that builds from perceptrons to a working digit classifier. Excellent for a deeper read.

6. **[Stanford CS231n — "Neural Networks Part 1"](https://cs231n.github.io/neural-networks-1/)** — The classic Stanford course notes on network architecture and layer design. Good reference material.

---

## Take-Home Exercises

> **Total estimated time: ~3.5 hours**

### Exercise 1: Get Comfortable with PyTorch Tensors (45 min)

The goal is to build muscle memory with the basic data structure you will use in every future session.

Using PyTorch:

1. Create tensors of different shapes: a scalar, a vector of length 5, a 3x4 matrix, and a 2x3x4 3D tensor. Print each one's `.shape` and `.ndim`.
2. Create two matrices of compatible shapes and multiply them with `@`. Print the resulting shape.
3. Reshape a `(2, 6)` tensor into `(3, 4)`, `(12,)`, and `(6, 2)`. Verify the data hasn't changed (just the arrangement).
4. Create a tensor on GPU (if available) with `tensor.to('cuda')` or `tensor.to('mps')`. Move it back to CPU. Print the device at each step.
5. Create a random tensor with `requires_grad=True` and perform a simple operation (e.g., sum all elements). Call `.backward()` on the result and print `.grad`. You do not need to understand gradients yet — just confirm that PyTorch tracked the operation.

**Deliverable:** A Python script or notebook with all operations and printed outputs.

### Exercise 2: Build and Run Your First Neural Network (1.5 hours)

Build a network that classifies handwritten digits (the classic MNIST task):

```python
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.view(-1))   # flatten 28x28 → 784
])

train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_data  = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=64)
```

1. Define an MLP with: input 784 → hidden 128 (ReLU) → hidden 64 (ReLU) → output 10.
2. Use `nn.CrossEntropyLoss` and `torch.optim.Adam` with a learning rate of 0.001.
3. Write a training loop that runs for 5 epochs. Print the average loss each epoch.
4. After training, evaluate on the test set and print the accuracy.
5. Pick 5 random test images. Print the model's predicted digit and the actual digit for each.

**Target:** You should reach around 97% test accuracy. If you are below 95%, something is off.

**Deliverable:** Working code with training loss per epoch, final test accuracy, and 5 sample predictions.

### Exercise 3: Experiment with Network Architecture (1 hour)

Using your MNIST network from Exercise 2, investigate how architecture choices affect performance. Train each variant for 5 epochs with the same settings and record the test accuracy:

1. **Shallow:** 784 → 10 (no hidden layers, just a direct linear layer).
2. **Narrow:** 784 → 16 (ReLU) → 10.
3. **Original:** 784 → 128 (ReLU) → 64 (ReLU) → 10.
4. **Wide:** 784 → 512 (ReLU) → 256 (ReLU) → 10.
5. **Deep:** 784 → 128 (ReLU) → 128 (ReLU) → 128 (ReLU) → 128 (ReLU) → 10.

Create a table or bar chart comparing the five architectures on test accuracy.

**Questions to answer:**
1. How much does the shallow (no hidden layer) network lose compared to the original? What does this tell you about the complexity of digit recognition?
2. Does going wider (512/256) improve much over the original (128/64)?
3. Does going deeper (4 hidden layers) help, or does it cause any issues?

**Deliverable:** Comparison table/chart and written answers.

### Bonus Exercise: Peek Inside the Network (optional, 30 min)

After training the original network from Exercise 2:

1. Extract the weight matrix from the first layer: `model[0].weight.data`.
2. This matrix has shape `(128, 784)`. Each row is a 784-dimensional vector that can be reshaped to 28x28 — it represents what that neuron is "looking for" in the input image.
3. Reshape and visualise the first 16 rows as 28x28 grayscale images using `matplotlib.pyplot.imshow`.
4. Do any of the visualised weights look like they detect edges, curves, or parts of digits?

**Deliverable:** A grid of 16 weight visualisations with a brief description of any patterns you notice.
