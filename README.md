# VAE PyTorch MNIST

Implementation of Variational Auto-Encoder (VAE) based on:
Auto-Encoding Variational Bayes — Kingma & Welling (2013)

---

## Task
Build a VAE with PyTorch using 2048 MNIST images to:
- Learn compressed representations of handwritten digits
- Generate new handwritten digits never seen before!

---

## The Complete Story in 6 Steps

### Step 1: The Problem
We have 2048 handwritten digit images.
We want to UNDERSTAND and GENERATE new digits.
But the math to do this directly is too complex!

Paper asks:
"How can we perform efficient inference
in models with intractable posteriors?"

### Step 2: Encoder
Encoder compresses each image into hidden code z.
Outputs TWO things:
- mu = center of the code
- sigma = spread/uncertainty

Math: qphi(z|x) = N(z; mu, sigma^2)

784 pixels -> 400 -> mu    (20 numbers)
                  -> sigma (20 numbers)

### Step 3: Reparameterization Trick
Problem: random sampling blocks gradient flow!

Solution (Section 2.4 of paper):
z = mu + sigma x epsilon,  epsilon ~ N(0,1)

epsilon = pure random noise (not trainable)
z       = depends on mu and sigma (trainable!)

Why epsilon ~ N(0,1)?
Standard reference noise.
Centered at 0, not too big, not too small.
Encoder sigma scales it appropriately.

### Step 4: Decoder
Decoder does OPPOSITE of Encoder.
Takes z and reconstructs the image!

Math: p(x|z) = Bernoulli(x; f(z))

20 numbers (z) -> 400 -> 784 pixels (28x28)

After training:
ANY random z -> Decoder -> new digit!

### Step 5: Loss Function (Equation 3 in paper)
L = -KL(q(z|x)||p(z)) + E[log p(x|z)]

Part 1: Reconstruction Loss
- Binary Cross Entropy
- Forces DECODER to draw correctly
- "How similar is output to input?"

Part 2: KL Divergence Loss
- Formula: -0.5 x sum(1 + log(sigma^2) - mu^2 - sigma^2)
- Forces ENCODER to keep z near N(0,1)
- "Is z organized near center?"

Balance:
- Reconstruction alone = memorizes, cannot generate
- KL alone            = organized but blurry
- BOTH together       = learns AND generates!

### Step 6: Training + Generation (Algorithm 1)

Training:
repeat 30 epochs:
  take 64 images -> Encoder -> mu, sigma
  -> z = mu + sigma x epsilon
  -> Decoder -> reconstructed image
  -> calculate loss
  -> update weights (Adam optimizer)

Results:
Epoch  1: Loss = 297  (untrained)
Epoch 15: Loss = 127  (learning!)
Epoch 30: Loss = 114  (converged!)
Loss improvement: 62%

Generation (after training):
Random z ~ N(0,1) -> Decoder -> New digit!

Why does ANY z create a digit?
KL loss organized the entire latent space
near N(0,1) during training.
Decoder learned to draw at EVERY point!
New digits = new combinations of learned patterns!

---

## Workflow Pipeline

TRAINING:
MNIST 60000 images
      |
Select 2048 images
      |
Batches of 64
      |
   ENCODER
784 -> 400 -> mu, sigma
      |
REPARAMETERIZATION
z = mu + sigma x epsilon
      |
   DECODER
20 -> 400 -> 784
      |
LOSS = Reconstruction + KL
      |
Backpropagation + Adam
      |
Repeat 30 epochs

GENERATION:
Random z ~ N(0,1)
      |
   DECODER
      |
New digit!

---

## Paper Connection

Encoder qphi(z|x)     -> class Encoder 784->400->mu,sigma
Latent variable z      -> LATENT_DIM = 20
Reparameterization     -> z = mu + sigma x epsilon
Decoder p(x|z)         -> class Decoder 20->400->784
ELBO Loss Equation 3   -> vae_loss() = recon + KL
AEVB Algorithm 1       -> Training loop 30 epochs
Generation z~N(0,1)    -> torch.randn() -> decoder

---

## Results

Dataset        : MNIST
Images used    : 2048
Latent dim     : 20
Epochs         : 30
Initial Loss   : 297.36
Final Loss     : 114.21
Improvement    : 62%

---

## Run

conda activate blast_env
python vae.py

---

## Reference

Kingma, D. P., & Welling, M. (2013).
Auto-Encoding Variational Bayes.
arXiv:1312.6114
