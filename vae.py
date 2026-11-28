import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import matplotlib
matplotlib.use('Agg')  # for linux without display
import matplotlib.pyplot as plt

# Settings
BATCH_SIZE = 64
NUM_IMAGES = 2048
LATENT_DIM = 20
EPOCHS     = 30
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Using device: {DEVICE}")

# MNIST
transform = transforms.ToTensor()
dataset = torchvision.datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)
subset = Subset(dataset, range(NUM_IMAGES))
dataloader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True)

# ─────────────────────────────
# ENCODER
# ─────────────────────────────
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(784, 400),
            nn.ReLU()
        )
        self.fc_mu      = nn.Linear(400, LATENT_DIM)
        self.fc_log_var = nn.Linear(400, LATENT_DIM)

    def forward(self, x):
        x = x.view(-1, 784)
        h = self.shared(x)
        mu      = self.fc_mu(h)
        log_var = self.fc_log_var(h)
        return mu, log_var

# ─────────────────────────────
# DECODER
# ─────────────────────────────
class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(LATENT_DIM, 400),
            nn.ReLU(),
            nn.Linear(400, 784),
            nn.Sigmoid()
        )

    def forward(self, z):
        return self.network(z)

# ─────────────────────────────
# FULL VAE
# ─────────────────────────────
class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, x):
        mu, log_var   = self.encoder(x)
        z             = self.reparameterize(mu, log_var)
        reconstructed = self.decoder(z)
        return reconstructed, mu, log_var

# ─────────────────────────────
# LOSS FUNCTION
# ─────────────────────────────
def vae_loss(reconstructed, original, mu, log_var):
    original   = original.view(-1, 784)
    recon_loss = nn.functional.binary_cross_entropy(
        reconstructed, original, reduction='sum'
    )
    kl_loss = -0.5 * torch.sum(
        1 + log_var - mu**2 - log_var.exp()
    )
    return recon_loss + kl_loss

# ─────────────────────────────
# TRAINING LOOP
# ─────────────────────────────
vae       = VAE().to(DEVICE)
optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)

print(f"\nStarting training for {EPOCHS} epochs...")

for epoch in range(EPOCHS):
    total_loss = 0
    for batch_images, _ in dataloader:
        batch_images          = batch_images.to(DEVICE)
        reconstructed, mu, log_var = vae(batch_images)
        loss                  = vae_loss(reconstructed, batch_images, mu, log_var)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / NUM_IMAGES
    print(f"Epoch {epoch+1:>3}/{EPOCHS}  |  Loss: {avg_loss:.2f}")

print("\nTraining complete!")

# ─────────────────────────────
# GENERATE NEW IMAGES
# ─────────────────────────────
print("\nGenerating new images...")

vae.eval()  # switch to evaluation mode

with torch.no_grad():  # no need to calculate gradients
    # Sample 16 random z vectors from N(0,1)
    z = torch.randn(16, LATENT_DIM).to(DEVICE)

    # Pass through decoder to generate images
    generated = vae.decoder(z)

    # Reshape from 784 back to 28x28
    generated = generated.view(16, 28, 28)

# ─────────────────────────────
# SAVE IMAGES
# ─────────────────────────────
fig, axes = plt.subplots(4, 4, figsize=(8, 8))
fig.suptitle('VAE Generated Images', fontsize=16)

for i, ax in enumerate(axes.flatten()):
    ax.imshow(generated[i].cpu().numpy(), cmap='gray')
    ax.axis('off')

plt.tight_layout()
plt.savefig('generated_images.png')
print("Images saved to generated_images.png!")

# ─────────────────────────────
# ALSO SAVE RECONSTRUCTION
# ─────────────────────────────
print("Saving reconstruction comparison...")

# get one real batch
real_images, _ = next(iter(dataloader))
real_images = real_images.to(DEVICE)

with torch.no_grad():
    reconstructed, _, _ = vae(real_images)

# show 8 original vs 8 reconstructed
fig, axes = plt.subplots(2, 8, figsize=(16, 4))
fig.suptitle('Top: Original    Bottom: Reconstructed', fontsize=14)

for i in range(8):
    # original
    axes[0, i].imshow(
        real_images[i].cpu().squeeze(), cmap='gray'
    )
    axes[0, i].axis('off')

    # reconstructed
    axes[1, i].imshow(
        reconstructed[i].cpu().view(28, 28).numpy(), cmap='gray'
    )
    axes[1, i].axis('off')

plt.tight_layout()
plt.savefig('reconstruction.png')
print("Reconstruction saved to reconstruction.png!")
print("\nAll done! Check your pytorch folder for the images.")
