# Session 10: The Modern AI Stack & Fine-Tuning

## Overview

This final session bridges the gap between the raw architectures you have learned and the AI tools you interact with daily. How does a model go from "predicting the next word" to "being a helpful assistant"? Why can you fine-tune a 70-billion-parameter model on a single GPU? What is actually happening when you prompt an LLM? This session covers the modern AI lifecycle: pre-training at scale, alignment, and efficient fine-tuning — the engineering that turns a raw Transformer into ChatGPT, Claude, or your company's custom AI.

---

## Reading Material

### 10.1 The Two-Phase Lifecycle of a Foundation Model

Modern LLMs are built in two distinct phases:

**Phase 1 — Pre-training (months, millions of dollars):**

A Transformer is trained on a massive corpus of text (trillions of tokens scraped from the internet, books, code repositories, etc.) with a simple objective: **predict the next token**. That is it. The model reads "The capital of France is" and learns to predict "Paris."

This is called **self-supervised learning** — no human labels are needed. The training data is the text itself, and the "label" for each token is simply the next token in the sequence.

After pre-training, the model has absorbed a broad understanding of language, facts, reasoning patterns, coding conventions, and more. But it is not yet useful as an assistant — it just completes text. Ask it a question and it might continue with another question instead of answering, because that is what often follows a question in the training data.

**Phase 2 — Post-training (days to weeks, much cheaper):**

The pre-trained model is refined to be actually *useful*:
1. **Instruction tuning:** Fine-tune on examples of (instruction, response) pairs so the model learns to follow instructions rather than just complete text.
2. **Alignment:** Further training to make the model helpful, harmless, and honest.

### 10.2 Instruction Tuning — Learning to Follow Directions

A pre-trained GPT model will complete "Write me a poem about the ocean" by generating... more prompts, random text, or perhaps a poem if you are lucky. It was trained to predict text, not to follow instructions.

**Instruction tuning** (also called **supervised fine-tuning / SFT**) fixes this by training on a dataset of (prompt, ideal response) pairs:

```
Prompt: "Write a haiku about autumn"
Response: "Crimson leaves descend\nBare branches touch the cold sky\nWinter whispers near"

Prompt: "Explain recursion to a 5-year-old"
Response: "Imagine you have a Russian nesting doll..."
```

After fine-tuning on thousands of such examples, the model learns the pattern: when given an instruction, produce a helpful response. The model's pre-trained knowledge remains intact — instruction tuning just teaches it *how to present* that knowledge.

### 10.3 Alignment — RLHF and DPO

Instruction tuning makes the model follow directions, but it does not guarantee the responses are *good*. The model might produce technically correct but unhelpful, verbose, or harmful outputs.

**RLHF (Reinforcement Learning from Human Feedback)** is the technique that made ChatGPT feel so much better than previous models:

1. **Collect preferences:** Show human raters two model responses to the same prompt. They pick which response is better.
2. **Train a reward model:** A separate model learns to predict which response a human would prefer.
3. **Optimise with RL:** The language model is fine-tuned to produce responses that score highly according to the reward model, using a reinforcement learning algorithm (typically PPO).

The result is a model that does not just follow instructions, but follows them in a way humans find helpful, clear, and safe.

**DPO (Direct Preference Optimization)** is a newer, simpler alternative to RLHF. Instead of training a separate reward model and using RL, DPO directly fine-tunes the language model on the preference data. It achieves similar results with less complexity and more training stability. Many recent models (including LLaMA variants) use DPO.

**The alignment landscape:**
- **RLHF:** Used by OpenAI (ChatGPT), Anthropic (Claude).
- **DPO:** Increasingly popular, used in LLaMA-based models and others.
- **Constitutional AI (CAI):** Anthropic's approach where the model critiques its own outputs against a set of principles.

### 10.4 Why Fine-Tuning Matters for You

As a developer, you will rarely pre-train a model from scratch (that costs millions of dollars and requires thousands of GPUs). Instead, you will **fine-tune** an existing model on your specific data. Common scenarios:

- Train a model on your company's documentation so it can answer internal questions.
- Adapt a model to your industry's specific terminology and conventions.
- Teach a model to produce output in a specific format (JSON, SQL, a particular template).
- Improve a model's performance on a specialised task where the general model is mediocre.

### 10.5 The Parameter Problem

Here is the challenge: models are enormous.

| Model | Parameters | Memory (float16) |
|-------|-----------|-------------------|
| GPT-2 | 1.5B | ~3 GB |
| LLaMA 2 7B | 7B | ~14 GB |
| LLaMA 2 70B | 70B | ~140 GB |

**Full fine-tuning** means updating *all* parameters. For a 7B model, you need to store the model weights (14 GB), gradients (14 GB), and optimiser states (28 GB for Adam) — roughly **56 GB just for a 7B model**. A 70B model requires over 500 GB, spread across multiple high-end GPUs.

This is impractical for most teams. Enter parameter-efficient fine-tuning.

### 10.6 LoRA — The Breakthrough in Efficient Fine-Tuning

**LoRA (Low-Rank Adaptation)** is the most widely used technique for efficient fine-tuning. The core insight is elegant:

Instead of modifying the full weight matrices in the Transformer, LoRA **freezes** all the original weights and adds small trainable matrices alongside them.

**The idea:**

A weight matrix in a Transformer layer might be 4096 x 4096 (about 16 million parameters). LoRA adds two much smaller matrices: A (4096 x 16) and B (16 x 4096). The product A × B is the same shape as the original weight matrix, but only has 131,072 parameters (the 16 is called the "rank" — hence "Low-Rank").

During fine-tuning, only A and B are trained. The original weights are untouched. At inference time, the LoRA matrices can be merged into the original weights with zero added latency.

**The numbers are dramatic:**

| Approach | Trainable Parameters | Memory Needed |
|----------|---------------------|---------------|
| Full fine-tuning of LLaMA 7B | 7,000,000,000 (100%) | ~56 GB |
| LoRA on LLaMA 7B (rank 16) | ~17,000,000 (0.24%) | ~16 GB |

You go from needing a cluster of GPUs to needing a single consumer GPU. That is the practical breakthrough.

**Why it works:** The key finding in the LoRA paper is that the weight changes during fine-tuning have **low intrinsic rank** — meaning the full-rank weight update can be well-approximated by a low-rank matrix. The model only needs to shift a few important "directions" in weight space to adapt to a new task.

### 10.7 QLoRA and Other PEFT Methods

**QLoRA** combines LoRA with **quantisation** — representing the frozen base model weights in 4-bit precision instead of 16-bit. This further reduces memory requirements, making it possible to fine-tune a 70B model on a single 48GB GPU.

**Other PEFT (Parameter-Efficient Fine-Tuning) methods:**
- **Prefix tuning:** Prepends learnable "soft prompt" tokens to the input.
- **Adapters:** Inserts small trainable bottleneck layers between the existing Transformer layers.
- **IA3:** Scales activations with learnable vectors. Even fewer parameters than LoRA.

LoRA remains the most popular due to its simplicity, effectiveness, and the mature tooling around it (HuggingFace PEFT library).

### 10.8 Prompt Engineering vs. Fine-Tuning vs. RAG

As a developer deciding how to customise an LLM for your use case, you have three main options:

| Approach | What It Does | When to Use It |
|----------|-------------|----------------|
| **Prompt Engineering** | Craft instructions in the prompt | Quick experiments, simple customisation, no training needed |
| **RAG (Retrieval-Augmented Generation)** | Retrieve relevant documents and include them in the prompt | When the model needs access to up-to-date or private knowledge |
| **Fine-Tuning (LoRA)** | Train the model on your specific data | When you need consistent style, format, or specialised behaviour |

**Typical decision process:**
1. Start with prompt engineering (zero cost, immediate iteration).
2. If the model needs access to specific knowledge it was not trained on, add RAG.
3. If the model's *behaviour* or *style* needs to change consistently, fine-tune with LoRA.

In practice, many production systems combine all three: a fine-tuned base model, with RAG for knowledge retrieval, and careful prompt engineering for each use case.

---

## Additional Learning Resources

1. **[Andrej Karpathy — "State of GPT" (Microsoft Build, 42 min)](https://www.youtube.com/watch?v=bZQun8Y4L2A)** — An outstanding overview of the full GPT training pipeline: pre-training, SFT, RLHF, and deployment. Watch this for the complete picture.

2. **[HuggingFace PEFT Documentation](https://huggingface.co/docs/peft)** — Official docs for the PEFT library, including LoRA, QLoRA, and other methods. Contains quickstart guides and tutorials.

3. **[Sebastian Raschka — "Practical Tips for Finetuning LLMs Using LoRA"](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)** — Excellent practical guide covering rank selection, which layers to target, and common pitfalls.

4. **[Chip Huyen — "Building LLM Applications for Production"](https://huyenchip.com/2023/04/11/llm-engineering.html)** — Comprehensive overview of the LLM application stack: prompting, fine-tuning, RAG, evaluation, and deployment. Great for the engineering perspective.

5. **[LoRA Paper — Hu et al. (2021)](https://arxiv.org/abs/2106.09685)** — The original LoRA paper. Sections 1-3 are very readable and explain the motivation and method clearly.

6. **[HuggingFace — "Fine-tune a pretrained model" Tutorial](https://huggingface.co/docs/transformers/training)** — Step-by-step tutorial on fine-tuning with the `transformers` and `peft` libraries.

---

## Take-Home Exercises

> **Total estimated time: ~4 hours**

### Exercise 1: Fine-Tune GPT-2 with LoRA (1.5 hours)

Fine-tune GPT-2 on a small custom dataset using LoRA:

```bash
pip install transformers peft datasets
```

1. **Choose a dataset:** Use a small text dataset (e.g., a collection of Shakespeare, movie scripts, cooking recipes, or any text style you want the model to mimic). You can create a simple text file with 50-100 examples, or use a dataset from HuggingFace like `"tiny_shakespeare"`.

2. **Load the base model:**

```python
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from peft import get_peft_model, LoraConfig, TaskType

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                              # rank
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["c_attn"],        # apply LoRA to attention layers
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()     # should show < 1% trainable
```

3. **Train** for 3-5 epochs.
4. **Generate text** from the fine-tuned model and compare to the base GPT-2 on the same prompts.

**Questions:**
1. How many parameters are trainable vs. frozen? What percentage?
2. Does the fine-tuned model's output style match the training data?
3. Does the model still generate coherent English, or has fine-tuning broken its general ability?

**Deliverable:** Training code, parameter count comparison, and generated samples from base vs. fine-tuned model.

### Exercise 2: Compare Base vs. Instruction-Tuned Models (1 hour)

Observe the difference between a raw pre-trained model and an instruction-tuned one:

```python
from transformers import pipeline

base_generator = pipeline("text-generation", model="gpt2")
# For instruction-tuned, use a small instruction model:
instruct_generator = pipeline("text-generation", model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
```

1. Send the same 5 prompts to both models. Use prompts that are clearly instructions:
   - "Explain quantum computing in simple terms."
   - "Write a Python function that reverses a string."
   - "List 3 pros and 3 cons of remote work."
   - "Summarise the plot of Romeo and Juliet in 2 sentences."
   - "What is the capital of Australia?"

2. Compare the outputs side by side.

**Questions:**
1. Does the base model follow the instructions, or does it just continue the text?
2. Does the instruction-tuned model produce structured, helpful responses?
3. For which prompts is the difference most dramatic?

**Deliverable:** Side-by-side outputs for all 5 prompts and written observations.

### Exercise 3: LoRA Rank Experiment (1 hour)

Investigate how LoRA rank affects fine-tuning quality:

1. Fine-tune GPT-2 using the same dataset from Exercise 1, but with different LoRA ranks: `r=1`, `r=4`, `r=16`, and `r=64`.
2. For each rank, record:
   - Number of trainable parameters.
   - Final training loss after 3 epochs.
   - Generate text with the same prompt and compare quality.

**Questions:**
1. How does the number of trainable parameters scale with rank?
2. At what rank does the quality of generation stop noticeably improving?
3. Is there a point of diminishing returns where more parameters do not help?
4. Based on this, what rank would you recommend as a good default?

**Deliverable:** Parameter count table, loss comparison, generated text samples, and recommendation.

### Bonus Exercise: Build a Simple RAG System (optional, 30 min)

Build a minimal Retrieval-Augmented Generation pipeline:

1. Create a "knowledge base" — a list of 10-20 short text passages about a topic (e.g., your company's FAQ, or facts about a niche topic the model would not know).
2. Use a sentence embedding model to embed each passage:

```python
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")
passage_embeddings = embedder.encode(passages)
```

3. Given a user query, embed the query and find the 3 most similar passages (using cosine similarity).
4. Concatenate those passages into a prompt and send to GPT-2 (or any LLM):

```
Context: {top 3 passages}
Question: {user query}
Answer:
```

5. Compare the model's answer with and without the retrieved context.

**Deliverable:** Code for the RAG pipeline, example query with and without retrieval, and observations on how the retrieved context changes the answer.
