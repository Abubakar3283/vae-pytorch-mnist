# 🧠 VAE PyTorch MNIST

> **Implementation of Variational Auto-Encoder (VAE)**
> Based on: *Auto-Encoding Variational Bayes* — Kingma & Welling (2013) — arXiv:1312.6114

---

## 📋 Task
Build a VAE with PyTorch using **2048 MNIST images** to:
- ✅ Learn compressed hidden representations of handwritten digits
- ✅ Generate **new** handwritten digits that never existed before!

---

## 🗺️ Complete Story in 6 Steps

### 🔵 Step 1 — The Problem
We have 2048 handwritten digit images.
Goal: UNDERSTAND patterns + GENERATE new digits.
Problem: The math to do this directly is too complex!

Paper asks:
"How can we perform efficient inference
 in models with intractable posteriors?"

---

### 🔵 Step 2 — Encoder
Encoder compresses each image into hidden code z.
NOT just one point — outputs TWO things:

- mu    = center of the code
- sigma = spread / uncertainty

Math: qphi(z|x) = N(z; mu, sigma^2)

    [28x28 image]
          ↓
    flatten to 784
          ↓
    Linear(784 → 400)
          ↓
    ┌─────┴─────┐
    ↓           ↓
  mu(20)     sigma(20)

---

### 🔵 Step 3 — Reparameterization Trick ⭐ KEY INNOVATION

PROBLEM:
  Sampling z randomly BLOCKS gradient flow!
  Cannot train the network!

SOLUTION (Section 2.4 of paper):
  z = mu + sigma x epsilon,   epsilon ~ N(0,1)

  epsilon = pure random noise  → NOT trainable
  mu      = learned by encoder → trainable ✅
  sigma   = learned by encoder → trainable ✅

WHY epsilon ~ N(0,1)?
  Standard reference noise
  Centered at 0, not too big, not too small
  Encoder sigma then scales it!

BEFORE trick:          AFTER trick:
  z ~ random             z = mu + sigma x epsilon
  gradient stuck 🧱      gradient flows ✅

---

### 🔵 Step 4 — Decoder
Decoder does OPPOSITE of Encoder.
Takes z and reconstructs full image!

Math: p(x|z) = Bernoulli(x; f(z))

  z (20 numbers)
        ↓
  Linear(20 → 400)
        ↓
  Linear(400 → 784)
        ↓
  Sigmoid (pixels 0 to 1)
        ↓
  [28x28 image]

After training:
  ANY random z → Decoder → New digit! ✨

---

### 🔵 Step 5 — Loss Function (Equation 3 in paper)

L = -KL(q(z|x) || p(z))  +  E[log p(x|z)]
    \____________________/   \______________/
          KL Loss              Reconstruction Loss

Part 1: Reconstruction Loss
  Formula : Binary Cross Entropy
  Purpose : Forces DECODER to draw correctly
  Question: How similar is output to input?

Part 2: KL Divergence Loss
  Formula : -0.5 x sum(1 + log(sigma^2) - mu^2 - sigma^2)
  Purpose : Forces ENCODER to keep z near N(0,1)
  Question: Is latent space organized?

Balance:
  Reconstruction only → memorizes, cannot generate ❌
  KL only             → organized but blurry        ❌
  BOTH together       → learns AND generates!       ✅

---

### 🔵 Step 6 — Training + Generation (Algorithm 1)

TRAINING LOOP:
  repeat for 30 epochs:
    take 64 images (minibatch)
          ↓
    Encoder → mu, sigma
          ↓
    z = mu + sigma x epsilon
          ↓
    Decoder → reconstructed image
          ↓
    Loss = Reconstruction + KL
          ↓
    Backprop → update weights

RESULTS:
  Epoch  1 → Loss: 297  (untrained)
  Epoch 15 → Loss: 127  (learning!)
  Epoch 30 → Loss: 114  (converged!) ✅
  Improvement: 62%

GENERATION:
  Random z ~ N(0,1) → Decoder → New digit! ✨

  Why does ANY z create a digit?
  → KL loss organized latent space near N(0,1)
  → Decoder learned patterns at EVERY point
  → New z = new combination of learned patterns!

---

## 🔄 Workflow Pipeline

╔══════════════════════════════════════════════╗
║           TRAINING PIPELINE                  ║
╠══════════════════════════════════════════════╣
║                                              ║
║   MNIST Dataset (60,000 images)              ║
║             ↓                               ║
║   Select 2048 images (Subset)               ║
║             ↓                               ║
║   Split into batches of 64 (DataLoader)     ║
║             ↓                               ║
║   ┌──────────────────────────────┐          ║
║   │          ENCODER             │          ║
║   │  [28x28] → flatten → 784     │          ║
║   │  Linear(784 → 400) + ReLU    │          ║
║   │  Linear(400 → mu)  (20 dim)  │          ║
║   │  Linear(400 → sigma)(20 dim) │          ║
║   └──────────────────────────────┘          ║
║             ↓                               ║
║   REPARAMETERIZATION TRICK                  ║
║   z = mu + sigma x epsilon ~ N(0,1)        ║
║             ↓                               ║
║   ┌──────────────────────────────┐          ║
║   │          DECODER             │          ║
║   │  z(20) → Linear → 400        │          ║
║   │  Linear(400 → 784) + Sigmoid │          ║
║   │  reshape → [28x28 image]     │          ║
║   └──────────────────────────────┘          ║
║             ↓                               ║
║   LOSS = Reconstruction + KL Divergence     ║
║             ↓                               ║
║   BACKPROPAGATION + ADAM OPTIMIZER          ║
║             ↓                               ║
║   Repeat for 30 epochs                      ║
║                                              ║
╠══════════════════════════════════════════════╣
║           GENERATION PIPELINE                ║
╠══════════════════════════════════════════════╣
║                                              ║
║   Sample random z ~ N(0,1)                  ║
║             ↓                               ║
║   Pass through Decoder ONLY                 ║
║             ↓                               ║
║   New handwritten digit generated! ✨        ║
║                                              ║
╚══════════════════════════════════════════════╝

---

## 🧠 Paper Connection

| Paper Concept         | Section | Our Code                      |
|-----------------------|---------|-------------------------------|
| Dataset X             | 2.1     | 2048 MNIST images             |
| Encoder qphi(z|x)     | 2.1     | class Encoder 784->400->mu,sigma |
| Latent variable z     | 2.1     | LATENT_DIM = 20               |
| Reparameterization    | 2.4     | reparameterize() function     |
| Decoder p(x|z)        | 3       | class Decoder 20->400->784    |
| ELBO Loss Equation 3  | 2.2     | vae_loss() = recon + KL       |
| AEVB Algorithm 1      | 2.3     | Training loop 30 epochs       |
| Generation z~N(0,1)   | 3       | torch.randn() -> decoder      |

---

## 📊 Results

| Metric           | Value   |
|------------------|---------|
| Dataset          | MNIST   |
| Images Used      | 2048    |
| Latent Dimension | 20      |
| Batch Size       | 64      |
| Epochs           | 30      |
| Initial Loss     | 297.36  |
| Final Loss       | 114.21  |
| Improvement      | ~62% ✅ |

---

## 🖼️ Generated Images
16 brand new digits — never existed before!

![Generated](generated_images.png)

---

## 🔁 Reconstruction
Top: Original MNIST | Bottom: VAE Reconstructed

![Reconstruction](reconstruction.png)

---

## ⚙️ Run

conda activate blast_env
python vae.py

---

## 📁 Project Structure

vae-pytorch-mnist/
├── vae.py                 ← complete VAE implementation
├── generated_images.png   ← 16 new generated digits
├── reconstruction.png     ← original vs reconstructed
├── README.md              ← this file
└── data/                  ← MNIST dataset (auto downloaded)

---

## 📖 Reference

Kingma, D. P., & Welling, M. (2013).
Auto-Encoding Variational Bayes.
arXiv:1312.6114
