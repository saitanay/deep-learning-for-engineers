# Session 9: Generative Latent Spaces

## Overview

So far, every network we have built takes an input and produces a *prediction*: a class label, a probability, a next token. This session shifts to networks that **generate entirely new data** — images, audio, video — that look like real examples but have never existed before. The key concept is the **latent space**: a compressed, abstract representation of data that the network learns to navigate. This is the architecture behind Stable Diffusion, Midjourney, DALL-E, and every image/video generation tool you have used.

---

## Reading Material

### 9.1 The Core Idea: Compression and Reconstruction

Imagine you need to describe a face to someone who will draw it for you. You would not list the colour of each pixel. Instead, you would say something like: "male, mid-30s, short dark hair, glasses, slight smile." Those few descriptors are a **compressed representation** — a high-level summary that captures the essential information while discarding irrelevant detail (exact pixel values, lighting noise, etc.).

Generative models learn to do exactly this:
1. **Encode:** Compress high-dimensional data (e.g., a 512x512 image = 786,432 numbers) into a small **latent vector** (e.g., 256 numbers).
2. **Decode:** Reconstruct the full image from that small vector.

If the model learns a good latent space, you can generate entirely new images by sampling random points in that space and decoding them. You can also do things like interpolate between two images smoothly, or modify specific attributes (add glasses, change hair colour) by moving along specific directions in the latent space.

### 9.2 Autoencoders — Learning to Compress

An **autoencoder** is the simplest version of this idea:

- **Encoder:** Takes an image and compresses it to a small latent vector (the "bottleneck").
- **Decoder:** Takes the latent vector and reconstructs the original image.
- **Training objective:** Make the output as close to the input as possible.

The bottleneck forces the encoder to learn which information is essential and which can be discarded. The decoder learns to expand that compressed representation back to full resolution.

```python
import torch.nn as nn

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 64),     # bottleneck: 784 → 64
        )
        self.decoder = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Sigmoid(),            # output pixels in [0, 1]
        )

    def forward(self, x):
        z = self.encoder(x)          # compress
        reconstructed = self.decoder(z)  # decompress
        return reconstructed
```

A plain autoencoder is useful for **dimensionality reduction** and **denoising**, but it has a problem for generation: the latent space is unstructured. There is no guarantee that a random point in the latent space will decode to a realistic image.

### 9.3 Variational Autoencoders (VAEs) — A Structured Latent Space

**Variational Autoencoders** fix this by adding a constraint: the encoder does not output a single point in latent space. Instead, it outputs a **distribution** (a mean and variance), and the actual latent vector is *sampled* from that distribution.

**Why this matters:** During training, the model is forced to make nearby points in the latent space decode to similar images. This creates a smooth, continuous latent space where:
- Moving along a direction gradually changes an attribute (smile → neutral → frown).
- Interpolating between two points produces plausible images at every step.
- Random samples from the space produce realistic outputs.

**The two losses in a VAE:**
1. **Reconstruction loss:** How well does the decoder reproduce the input? (same as a regular autoencoder)
2. **KL divergence loss:** How close is the encoder's distribution to a standard normal distribution? This regularises the latent space, preventing it from collapsing into disconnected clusters.

The KL loss is what makes the latent space "structured" and navigable. Without it, you get an autoencoder. With it, you get a generative model.

### 9.4 Diffusion Models — Learning to Denoise

**Diffusion models** are the architecture behind Stable Diffusion, DALL-E 2/3, and Midjourney. They approach generation from a completely different angle than VAEs.

**The concept (forward process):**

Start with a real image. Gradually add random noise to it, step by step, until it becomes pure static (Gaussian noise). This is like slowly dissolving a photo into TV snow.

**The model (reverse process):**

Train a neural network to **reverse** this process — given a noisy image and the noise level, predict and remove the noise. If the model can do this well, you can start from pure random noise and iteratively denoise it into a realistic image.

**Why this works so well:**
- The model only needs to learn one thing: "given this noisy image, what does a slightly less noisy version look like?" This is a much simpler task than generating an entire image from scratch.
- Each denoising step is a small, manageable transformation.
- The process is highly controllable — you can guide it with text prompts (text-to-image generation).

### 9.5 Text-to-Image: How Stable Diffusion Works

The full Stable Diffusion pipeline combines three components:

1. **Text encoder (CLIP):** Converts a text prompt ("a cat wearing a top hat, oil painting") into a vector representation that captures the semantic meaning.
2. **U-Net (the diffusion model):** Takes a noisy image and the text embedding, and predicts the noise to remove. The text embedding guides the denoising toward the described content.
3. **VAE decoder:** The U-Net operates in **latent space** (not pixel space) for efficiency. A VAE decoder converts the final latent output back to a full-resolution image.

This is why Stable Diffusion is so fast compared to earlier approaches: the expensive denoising happens in a small 64x64 latent space, and the VAE decoder upscales the result to 512x512 pixels at the end.

**Classifier-Free Guidance (CFG):** The "guidance scale" parameter you see in image generation tools controls how strongly the model follows the text prompt vs. generating freely. Higher guidance = more faithful to the prompt but potentially less diverse.

### 9.6 GANs — A Brief Mention

**Generative Adversarial Networks (GANs)** were the dominant generative model before diffusion models. A GAN has two networks:
- A **generator** that creates fake images.
- A **discriminator** that tries to distinguish real images from fakes.

They train in opposition: the generator gets better at fooling the discriminator, while the discriminator gets better at detecting fakes. This adversarial dynamic produces remarkably sharp images.

GANs have largely been replaced by diffusion models for image generation because diffusion models are more stable to train, produce higher diversity, and are easier to control with text conditioning. However, GANs remain relevant in some real-time applications due to their fast inference speed.

### 9.7 The Latent Space Is the Key Concept

Across all these architectures — autoencoders, VAEs, diffusion models, GANs — the unifying concept is the **latent space**: a compressed representation where nearby points correspond to similar data.

Understanding latent spaces gives you intuition for:
- **Why image editing tools can change specific attributes** (they move along specific directions in latent space).
- **Why interpolation between images produces smooth transitions** (the space is continuous).
- **Why "prompt engineering" works** (text conditioning steers the generation within the latent space).
- **Why models sometimes produce weird artifacts** (they hit regions of latent space that were not well-covered during training).

---

## Additional Learning Resources

1. **[Computerphile — "How AI Image Generators Work (Stable Diffusion)" (YouTube, 16 min)](https://www.youtube.com/watch?v=1CIpzeNxIhU)** — Clear, accessible explanation of the diffusion process with good visual examples.

2. **[Lilian Weng — "What are Diffusion Models?"](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)** — Comprehensive blog post covering the math and intuition behind diffusion models. The go-to reference.

3. **[Jay Alammar — "The Illustrated Stable Diffusion"](https://jalammar.github.io/illustrated-stable-diffusion/)** — Visual walkthrough of the Stable Diffusion pipeline, from text prompt to generated image.

4. **[Arxiv Insights — "Variational Autoencoders" (YouTube, 15 min)](https://www.youtube.com/watch?v=9zKuYvjFFS8)** — Intuitive explanation of VAEs with clear diagrams.

5. **[HuggingFace Diffusion Models Course](https://huggingface.co/learn/diffusion-course/unit1)** — Free, hands-on course covering diffusion models from concept to code.

6. **[Andrej Karpathy — "Building a Diffusion Model from Scratch" (YouTube)](https://www.youtube.com/watch?v=pea3sH6orMc)** — Builds a working diffusion model step by step in code.

---

## Take-Home Exercises

> **Total estimated time: ~4 hours**

### Exercise 1: Build an Autoencoder for MNIST (1 hour)

Build, train, and explore a simple autoencoder:

1. **Architecture:** Encoder: 784 → 128 (ReLU) → 32 (latent). Decoder: 32 → 128 (ReLU) → 784 (Sigmoid).
2. **Train** for 20 epochs on MNIST with Adam (lr=0.001) and MSE loss (compare reconstructed pixels to original pixels).
3. **Visualise reconstructions:** For 10 test images, show the original and the reconstruction side by side. How much detail is lost?
4. **Explore the latent space:** Encode all test images and extract their 32-dimensional latent vectors. Use `sklearn.manifold.TSNE` to project them to 2D and scatter-plot them, coloured by digit class. Do similar digits cluster together?
5. **Try different bottleneck sizes:** Train with latent dimensions of 2, 8, 32, and 128. Compare reconstruction quality. At what size does the reconstruction start to look good?

**Deliverable:** Reconstruction visualisations, t-SNE plot, and bottleneck comparison.

### Exercise 2: Latent Space Interpolation (1 hour)

Using your autoencoder from Exercise 1 (with latent dim = 32):

1. Pick two test images of different digits (e.g., a "3" and a "7").
2. Encode both to get their latent vectors `z_3` and `z_7`.
3. Create 10 intermediate latent vectors by linearly interpolating: `z_i = z_3 * (1 - t) + z_7 * t` for `t` in `[0.0, 0.1, 0.2, ..., 1.0]`.
4. Decode all 10 intermediate vectors and display the resulting images in a row.
5. Repeat for two other digit pairs (e.g., "1" → "9", "4" → "6").

**Questions:**
1. Does the transition look smooth and gradual?
2. At what point in the interpolation does the digit "change" from one to the other?
3. Do the intermediate images look like plausible digits, or do some look like impossible shapes?

**Deliverable:** Three rows of interpolated images and written answers.

### Exercise 3: Run a Diffusion Pipeline (1.5 hours)

Use HuggingFace's `diffusers` library to run a pre-trained diffusion model:

```bash
pip install diffusers transformers accelerate
```

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
)
pipe = pipe.to("cuda")   # or "mps" on Apple Silicon

image = pipe("a photograph of a golden retriever wearing sunglasses on a beach").images[0]
image.save("output.png")
```

**Note:** If you do not have a GPU, use `stabilityai/stable-diffusion-2-1-base` with `float32` on CPU (will be slow but works), or use the free Colab GPU runtime.

1. Generate images for 5 different text prompts of your choice. Vary the subjects and styles (e.g., photorealistic, oil painting, pixel art).
2. **Guidance scale experiment:** For one prompt, generate with `guidance_scale` values of 1.0, 5.0, 7.5, 15.0, and 25.0. Display the results in a row. How does guidance scale affect the output?
3. **Step count experiment:** For one prompt, generate with `num_inference_steps` values of 5, 10, 20, 50, and 100. How many steps are needed for a reasonable image? Where do you hit diminishing returns?
4. **Negative prompts:** Try the same prompt with and without a negative prompt (e.g., `negative_prompt="blurry, low quality"`). Compare the results.

**Deliverable:** All generated images, comparison grids for guidance and steps experiments, and brief observations.

### Bonus Exercise: VAE Latent Space of Stable Diffusion (optional, 30 min)

Explore the VAE component of Stable Diffusion independently:

```python
from diffusers import AutoencoderKL
from PIL import Image
import torchvision.transforms as transforms

vae = AutoencoderKL.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="vae")
```

1. Load a real photograph and encode it to Stable Diffusion's latent space. Print the latent tensor shape.
2. Decode it back to an image. How does the reconstruction compare to the original?
3. Add a small amount of random noise to the latent vector and decode. How does the output change?
4. What is the compression ratio? (original image dimensions vs. latent dimensions)

**Deliverable:** Original vs. reconstructed image comparison and compression ratio calculation.
