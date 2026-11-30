# 🧠 VAE PyTorch MNIST

> Variational Auto-Encoder based on Auto-Encoding Variational Bayes — Kingma & Welling (2013)

![Python](https://img.shields.io/badge/Python-3.9-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange) ![Dataset](https://img.shields.io/badge/Dataset-MNIST-green)

---

## 📋 Task
Build a VAE with PyTorch using 2048 MNIST images to learn hidden representations and generate new handwritten digits!

---

## 🗺️ Complete Story in 6 Steps

### 🔵 Step 1 — The Problem
We have 2048 handwritten digit images. We want to understand their patterns and generate new ones. The math to do this directly is too complex — the paper introduces VAE as an efficient solution.

### 🔵 Step 2 — Encoder qφ(z|x)
Encoder compresses each image (784 pixels) into a small hidden code z (20 numbers). It outputs two things:
- μ (mu) = center of the code
- σ (sigma) = spread / uncertainty

### 🔵 Step 3 — Reparameterization Trick ⭐
Random sampling blocks gradient flow — so the paper uses a clever trick:

**z = μ + σ × ε,   ε ~ N(0,1)**

- ε = pure random noise (not trainable)
- μ and σ = learned by encoder (trainable ✅)

### 🔵 Step 4 — Decoder pθ(x|z)
Decoder does the opposite of Encoder. Takes z (20 numbers) and reconstructs a full image (784 pixels). After training: any random z → Decoder → new digit! ✨

### 🔵 Step 5 — Loss Function (Equation 3)
**Loss = Reconstruction Loss + KL Divergence**

| Part | Purpose |
|------|---------|
| Reconstruction Loss | Forces DECODER to draw correctly |
| KL Divergence Loss | Forces ENCODER to keep z near N(0,1) |

Both parts together = model that learns AND generates ✅

### 🔵 Step 6 — Training + Generation

| Epoch | Loss | Status |
|-------|------|--------|
| 1 | 297.36 | Untrained |
| 15 | 127.80 | Learning |
| 30 | 114.21 | Converged ✅ |

Generation: Random z ~ N(0,1) → Decoder → New digit! ✨

---

## 🔄 Workflow Pipeline

| Step | Process |
|------|---------|
| 1 | MNIST 60,000 images → Select 2048 |
| 2 | Split into batches of 64 |
| 3 | ENCODER: 784 → 400 → μ, σ |
| 4 | Reparameterization: z = μ + σ × ε |
| 5 | DECODER: 20 → 400 → 784 |
| 6 | Loss = Reconstruction + KL |
| 7 | Repeat 30 epochs |
| 8 | Random z ~ N(0,1) → DECODER → New digit ✨ |

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Dataset | MNIST |
| Images | 2048 |
| Latent Dim | 20 |
| Epochs | 30 |
| Initial Loss | 297.36 |
| Final Loss | 114.21 |
| Improvement | ~62% ✅ |

---

## 🖼️ Generated Images
![Generated](generated_images.png)

## 🔁 Reconstruction
![Reconstruction](reconstruction.png)

---

## 📖 Reference
Kingma, D. P., & Welling, M. (2013). Auto-Encoding Variational Bayes. arXiv:1312.6114
