# Deep Learning for Engineers

A 10-session course that takes working software engineers from calling AI APIs to understanding what happens inside them. No hand-waving, no toy examples dressed up as insight — just the real architectures, explained for people who already know how to build software.

---

## Who This Course Is For

This course is designed for **full-stack engineers and working professionals** who:

- Use GenAI tools daily (ChatGPT, Copilot, Stable Diffusion) and want to understand how they actually work.
- Have strong programming skills but limited formal ML background.
- Want structural, architectural understanding — not another "What is AI?" overview.
- Are comfortable with Python and can pick up a new library quickly.

**Prerequisites:** Proficiency in Python. Familiarity with NumPy is helpful but not required. No prior machine learning or calculus knowledge is assumed — concepts are introduced as needed with intuition-first explanations.

---

## How the Course Is Designed

**Concept-first, not math-first.** Every topic leads with intuition, analogies, and practical context. Formulas appear as reference, not as the primary teaching vehicle. The goal is understanding *what* things do and *why* they matter, not deriving equations.

**Hands-on from session one.** Each session includes take-home exercises (~4 hours) that use real frameworks (PyTorch, HuggingFace Transformers) to build, train, and experiment with models. Learning comes from observation and experimentation, not from reimplementing algorithms by hand.

**Progressive architecture.** The course follows the historical and conceptual arc of deep learning — from single neurons to Transformers to modern LLM fine-tuning — with each session building directly on the previous ones.

**Curated resources.** Every session includes 5-6 carefully selected external resources (videos, blog posts, interactive tools) for deeper exploration.

---

## Course Outline

| Session | Topic | You Will Learn |
|---------|-------|----------------|
| **1** | [The Anatomy of a Neural Network](session1.md) | Computational graphs, neurons, tensors, MLPs — what a network actually *is* |
| **2** | [Activation Functions & Non-Linearity](session2.md) | Why depth is useless without non-linearity, ReLU, GELU, Sigmoid, Softmax |
| **3** | [Loss & Gradient Descent](session3.md) | How the network measures error and updates its weights to learn |
| **4** | [Backpropagation & Training Dynamics](session4.md) | How gradients flow backward, overfitting, dropout, batch normalisation |
| **5** | [Convolutional Neural Networks (CNNs)](session5.md) | How networks process images using sliding filters and pooling |
| **6** | [RNNs & LSTMs](session6.md) | How networks handle sequential data, and why they struggle with long sequences |
| **7** | [Attention Mechanisms](session7.md) | The breakthrough idea that lets models look at everything at once |
| **8** | [Transformer Architecture Deep Dive](session8.md) | How GPT, BERT, and Claude are built — encoders, decoders, multi-head attention |
| **9** | [Generative Latent Spaces](session9.md) | Autoencoders, VAEs, diffusion models — how Stable Diffusion generates images |
| **10** | [The Modern AI Stack & Fine-Tuning](session10.md) | Pre-training, RLHF, LoRA — how raw models become useful assistants |

---

## Session Structure

Every session follows the same format:

1. **Overview** — What you will learn and why it matters.
2. **Reading Material** — Core concepts explained with analogies, diagrams, and practical code examples.
3. **Additional Learning Resources** — 5-6 curated links to videos, blog posts, and interactive tools.
4. **Take-Home Exercises** — 3-4 hands-on exercises (~4 hours total) focused on building, experimenting, and observing behaviour.
5. **Bonus Exercise** — An optional deeper-dive exercise for those who want to go further.

---

## Tools & Setup

The exercises use the following Python libraries:

- **[PyTorch](https://pytorch.org/)** — The primary deep learning framework used throughout the course.
- **[torchvision](https://pytorch.org/vision/)** — Datasets and utilities for computer vision (Sessions 1-5).
- **[HuggingFace Transformers](https://huggingface.co/docs/transformers)** — Pre-trained models and fine-tuning tools (Sessions 8-10).
- **[HuggingFace PEFT](https://huggingface.co/docs/peft)** — LoRA and parameter-efficient fine-tuning (Session 10).
- **[HuggingFace Diffusers](https://huggingface.co/docs/diffusers)** — Diffusion model pipelines (Session 9).
- **matplotlib / seaborn** — Plotting and visualisation.
- **scikit-learn** — Utility functions and datasets.

A GPU is recommended for Sessions 6-10 but not strictly required. [Google Colab](https://colab.research.google.com/) (free tier) provides a GPU runtime sufficient for all exercises.

---

## Additional Resources

Browse the **[Resources](resources.md)** page for interactive explainers, video series, books, and tools that complement the sessions.

---

## Disclaimer

This course content is AI-generated. I do not claim authorship of the material. These resources were curated to create some structure for a team upskilling program.
