# VAE PyTorch MNIST

Implementation of **Variational Auto-Encoder (VAE)** based on the paper:
> *Auto-Encoding Variational Bayes* — Kingma & Welling (2013)

---

## 📋 Task
Build a VAE with PyTorch using 2048 MNIST images to:
- Learn compressed representations of handwritten digits
- Generate new handwritten digits never seen before

---

## 🧠 Paper Connection

| Paper Concept | Our Implementation |
|---|---|
| Encoder qφ(z\|x) | `class Encoder` (784→400→μ,σ) |
| Latent variable z | `LATENT_DIM = 20` |
| Reparameterization trick | `z = μ + σ × ε` |
| Decoder pθ(x\|z) | `class Decoder` (20→400→784) |
| ELBO Loss | `vae_loss()` = recon + KL |
| AEVB Algorithm | Training loop (30 epochs) |

---

## 🔄 Workflow Pipeline

```
┌─────────────────────────────────────────────┐
│              TRAINING PIPELINE               │
├─────────────────────────────────────────────┤
│                                             │
│  MNIST Dataset (60,000 images)              │
│         ↓                                  │
│  Select 2048 images (Subset)               │
│         ↓                                  │
│  Split into batches of 64 (DataLoader)     │
│         ↓                                  │
│  ┌──────────────────────────────┐          │
│  │         ENCODER              │          │
│  │  [28×28 image] → flatten     │          │
│  │  784 → Linear → 400          │          │
│  │  400 → Linear → μ  (20)      │          │
│  │  400 → Linear → σ  (20)      │          │
│  └──────────────────────────────┘          │
│         ↓                                  │
│  REPARAMETERIZATION TRICK                  │
│  z = μ + σ × ε,  ε ~ N(0,1)              │
│         ↓                                  │
│  ┌──────────────────────────────┐          │
│  │         DECODER              │          │
│  │  z(20) → Linear → 400        │          │
│  │  400   → Linear → 784        │          │
│  │  784   → Sigmoid → image     │          │
│  └──────────────────────────────┘          │
│         ↓                                  │
│  LOSS FUNCTION                             │
│  Total = Reconstruction + KL Divergence    │
│         ↓                                  │
│  BACKPROPAGATION + OPTIMIZER (Adam)        │
│         ↓                                  │
│  Repeat for 30 epochs                      │
│                                             │
└─────────────────────────────────────────────┘

┌─────────────────────────────────────────────┐
│             GENERATION PIPELINE              │
├─────────────────────────────────────────────┤
│                                             │
│  Sample random z ~ N(0,1)                  │
│         ↓                                  │
│  Pass through Decoder only                 │
│         ↓                                  │
│  New handwritten digit generated! ✨        │
│                                             │
└─────────────────────────────────────────────┘
```

---

## 📊 Results

| Metric | Value |
|---|---|
| Dataset | MNIST |
| Images used | 2048 |
| Latent dimension | 20 |
| Epochs | 30 |
| Initial Loss | 297.36 |
| Final Loss | 114.21 |
| Loss improvement | ~62% |

---

## 🖼️ Generated Images
![Generated](generated_images.png)

## 🔁 Reconstruction
![Reconstruction](reconstruction.png)

---

## 📁 Project Structure
