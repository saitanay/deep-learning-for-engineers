# Session 5: Processing Spatial Data — Convolutional Neural Networks (CNNs)

## Overview

So far, every network we have built has been "fully connected" — every neuron sees every input. That works fine for small, structured data, but it falls apart for images. A 1080p image has over 2 million pixels. Connecting every pixel to every neuron in the first hidden layer would require *billions* of parameters for just one layer. CNNs solve this with a clever architectural insight: instead of looking at the entire image at once, use small sliding filters that scan across the image looking for local patterns like edges, corners, and textures. This session covers how convolutions work, why they are so effective for spatial data, and how to build and train a CNN.

---

## Reading Material

### 5.1 Why Dense Networks Fail on Images

In Session 1, we classified MNIST digits by flattening each 28x28 image into a vector of 784 numbers and feeding it into an MLP. That approach has two fundamental problems when applied to real images:

**Problem 1 — Too many parameters:** A 224x224 RGB image has 150,528 input values. A single dense hidden layer of 1,024 neurons would need 150,528 × 1,024 = **154 million** parameters. For just one layer. This is computationally absurd and will overfit immediately.

**Problem 2 — Spatial information is destroyed:** When you flatten a 2D image into a 1D vector, the network has no idea which pixels are next to each other. A pixel at position (0, 0) and a pixel at position (0, 1) are adjacent in the image, but after flattening, the network treats them no differently than two pixels on opposite corners. Local patterns (edges, shapes) are invisible.

CNNs solve both problems by using **convolutional layers** that process small local regions of the image at a time.

### 5.2 The Convolution Operation

A convolution uses a small grid of weights called a **filter** (or **kernel**) — typically 3x3 or 5x5 — that slides across the image one position at a time:

1. Place the filter over a small patch of the image.
2. Multiply each filter weight by the corresponding pixel value and sum the results.
3. That sum becomes one pixel in the output (called a **feature map**).
4. Slide the filter one position to the right (or down) and repeat.

**What this accomplishes:** A single filter detects one specific local pattern wherever it appears in the image. A 3x3 filter might learn to detect vertical edges, horizontal edges, or corners. Crucially, **the same filter is used across the entire image** — this is called **weight sharing** — so the network can detect "vertical edge" whether it appears in the top-left or bottom-right. This is why CNNs are said to have **translation invariance**.

**How many filters?** Each convolutional layer typically has many filters (32, 64, 128, etc.). Each filter produces its own feature map, and the set of all feature maps becomes the output of that layer. More filters = more different patterns the layer can detect.

**Parameter savings:** A 3x3 filter has only 9 parameters (plus a bias), regardless of the image size. A convolutional layer with 32 filters of size 3x3 on a 3-channel (RGB) input has `32 × (3 × 3 × 3 + 1) = 896` parameters. Compare that to the 154 million a dense layer would need.

### 5.3 Pooling — Reducing the Size

After convolution, **pooling** layers reduce the spatial dimensions (height and width) of the feature maps. The most common type is **max pooling**: slide a small window (usually 2x2) across the feature map and keep only the maximum value in each window.

**Why pool?**
- Reduces computation for subsequent layers (fewer values to process).
- Builds more spatial invariance — small shifts in the input image produce the same pooled output.
- Forces the network to focus on the strongest activations rather than exact positions.

A 2x2 max pool with stride 2 cuts the height and width in half. So a 28x28 feature map becomes 14x14.

### 5.4 The CNN Architecture Pattern

Most CNNs follow the same high-level pattern:

```
[Conv → Activation → Pool] × N  →  Flatten  →  Dense layers  →  Output
```

1. **Convolutional blocks** (repeated several times): Each block applies convolution, an activation (ReLU), and pooling. Early blocks detect simple features (edges, gradients). Later blocks detect complex features (shapes, object parts).
2. **Flatten:** Convert the final 2D feature maps into a 1D vector.
3. **Dense layers:** One or two fully connected layers to combine the extracted features into a final prediction.
4. **Output:** Softmax for classification.

**Classic architecture example — a simple MNIST CNN:**

```python
import torch.nn as nn

model = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3, padding=1),   # 1 input channel → 32 filters
    nn.ReLU(),
    nn.MaxPool2d(2),                                # 28x28 → 14x14

    nn.Conv2d(32, 64, kernel_size=3, padding=1),   # 32 → 64 filters
    nn.ReLU(),
    nn.MaxPool2d(2),                                # 14x14 → 7x7

    nn.Flatten(),                                   # 64 × 7 × 7 = 3136
    nn.Linear(3136, 128),
    nn.ReLU(),
    nn.Linear(128, 10),                             # 10 digit classes
)
```

This network has roughly 430,000 parameters — far fewer than a fully connected network of equivalent power — and achieves over 99% accuracy on MNIST.

### 5.5 Landmark CNN Architectures (Brief History)

Understanding the evolution helps you pick architectures and appreciate the design space:

- **LeNet-5 (1998):** The original CNN by Yann LeCun for digit recognition. Two conv layers, two pooling layers, and two dense layers. Proved that convolutions work.
- **AlexNet (2012):** Won the ImageNet competition by a large margin, triggering the deep learning revolution. Deeper, wider, used ReLU and GPU training.
- **VGG (2014):** Showed that very deep networks (16-19 layers) of simple 3x3 convolutions outperform shallower networks with larger filters.
- **ResNet (2015):** Introduced **skip connections** (residual connections) that allow training of extremely deep networks (50-152+ layers) without vanishing gradients. The skip connection idea remains a core component of modern architectures including Transformers.

### 5.6 When to Use CNNs

CNNs are the right tool when your data has **spatial structure** — when nearby elements are related:

- **Images and video** — the classic use case.
- **Audio spectrograms** — treating time-frequency representations as 2D images.
- **Medical imaging** — X-rays, MRIs, pathology slides.
- **Satellite imagery** — land use classification, object detection.

For 1D sequential data (text, time series), RNNs and Transformers (Sessions 6-8) are generally better, though 1D convolutions are used in some sequence models.

---

## Additional Learning Resources

1. **[3Blue1Brown — "But what is a convolution?" (23 min)](https://www.youtube.com/watch?v=KuXjwB4LzSA)** — Visual, intuition-first explanation of the convolution operation from a mathematical perspective.

2. **[CNN Explainer — Interactive Visualisation](https://poloclub.github.io/cnn-explainer/)** — An incredible interactive tool that lets you see what each layer of a CNN does in real time as you feed in an image. Highly recommended.

3. **[Stanford CS231n — "Convolutional Neural Networks"](https://cs231n.github.io/convolutional-networks/)** — The definitive course notes on CNNs, covering convolutions, pooling, and practical architecture design.

4. **[Computerphile — "How Convolutional Neural Networks Work" (YouTube, 12 min)](https://www.youtube.com/watch?v=JB8T_zN7ZC0)** — Accessible explanation with good diagrams.

5. **[Andrej Karpathy — "CS231n Lecture 5: Convolutional Neural Networks" (YouTube, 1 hr)](https://www.youtube.com/watch?v=bNb2fEVKeEo)** — Full lecture from Stanford. Watch at 1.5x if you want the complete deep dive.

6. **[PyTorch — "Training a Classifier" Tutorial](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)** — Official PyTorch tutorial that walks through building a CNN for CIFAR-10 image classification.

---

## Take-Home Exercises

> **Total estimated time: ~4 hours**

### Exercise 1: MLP vs CNN on MNIST (1 hour)

Compare the fully connected approach (Session 1) against a CNN:

1. **Model A (MLP):** Flatten the image to 784 → 128 (ReLU) → 64 (ReLU) → 10. Use the same approach from Session 1.
2. **Model B (CNN):** Use the CNN architecture from section 5.4 above.
3. Train both for 5 epochs with Adam (lr=0.001).
4. Record training time per epoch, total parameters (use `sum(p.numel() for p in model.parameters())`), and final test accuracy.

Create a comparison table:

| | MLP | CNN |
|---|---|---|
| Parameters | | |
| Accuracy | | |
| Time / epoch | | |

**Questions:**
1. Which model achieves higher accuracy?
2. Which has fewer parameters?
3. Why does the CNN perform better despite having fewer parameters?

**Deliverable:** Comparison table, brief explanation.

### Exercise 2: Build a CNN for CIFAR-10 (1.5 hours)

CIFAR-10 is a step up from MNIST: 32x32 colour images across 10 classes (airplane, car, bird, cat, deer, dog, frog, horse, ship, truck).

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_data = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_data  = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=64)
```

1. Design a CNN with at least 3 convolutional layers, increasing the number of filters (e.g., 32 → 64 → 128). Use BatchNorm and Dropout.
2. Train for 15 epochs with Adam (lr=0.001).
3. Plot the training and validation loss curves.
4. Report the final test accuracy.

**Target:** 70-75% accuracy is good. Over 80% is excellent for a simple architecture.

**Hints:**
- Input shape is `(3, 32, 32)` — 3 colour channels.
- After convolutions and pooling, you need to calculate the correct flattened size for the dense layer. A quick way: run a dummy tensor through the conv layers and check the output shape.

**Deliverable:** Model definition, loss curves, and final accuracy.

### Exercise 3: Visualise What the CNN Learns (1 hour)

After training your CIFAR-10 model:

1. **Visualise filters:** Extract the first convolutional layer's filters (`model[0].weight.data`). For a layer with 32 filters of size 3x3x3, display the first 16 as small colour images using `matplotlib`.
2. **Visualise feature maps:** Pick a single test image. Pass it through just the first convolutional layer and plot the resulting 32 feature maps as a grid of grayscale images. Which feature maps seem to detect edges? Which detect colour changes?
3. **Class confusion:** After evaluating on the test set, create a **confusion matrix** using `sklearn.metrics.confusion_matrix`. Which classes does the model confuse most often? (e.g., does it mix up "cat" and "dog"?)

**Deliverable:** Filter visualisation, feature map grid, confusion matrix plot, and observations.

### Bonus Exercise: The Power of Pre-trained Models (optional, 30 min)

Instead of training from scratch, use a pre-trained ResNet-18:

```python
from torchvision import models

model = models.resnet18(pretrained=True)
model.fc = nn.Linear(512, 10)    # replace the final layer for 10 CIFAR classes
```

1. Freeze all layers except the final one: `for param in model.parameters(): param.requires_grad = False`, then unfreeze `model.fc`.
2. Train for 5 epochs on CIFAR-10.
3. Compare the accuracy to your from-scratch CNN.

This is **transfer learning** — using features learned on ImageNet (millions of images, 1000 classes) and adapting them to your task. It is the standard approach in practice for image tasks.

**Deliverable:** Accuracy comparison and a brief comment on why transfer learning works so well.
