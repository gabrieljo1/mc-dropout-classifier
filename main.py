"""
Step 2: Data Loading, Normalisation & Visualisation
Uncertainty-Aware Image Classifier — Fashion-MNIST + MC Dropout
"""

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ── 1. Class labels ───────────────────────────────────────────────────────────
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal",      "Shirt",   "Sneaker",  "Bag",   "Ankle boot",
]

# ── 2. Transforms ─────────────────────────────────────────────────────────────
# Fashion-MNIST statistics (grayscale): mean=0.2860, std=0.3530
# These are the canonical per-channel values computed over the training set.
FMNIST_MEAN = (0.2860,)
FMNIST_STD  = (0.3530,)

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),          # light augmentation
    transforms.RandomCrop(28, padding=2),       # small translation invariance
    transforms.ToTensor(),                      # → [0,1] float tensor (C,H,W)
    transforms.Normalize(FMNIST_MEAN, FMNIST_STD),
])

# No augmentation at test time — only normalise
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(FMNIST_MEAN, FMNIST_STD),
])

# ── 3. Datasets ───────────────────────────────────────────────────────────────
train_dataset = datasets.FashionMNIST(
    root="./data", train=True,  download=True, transform=train_transform
)
test_dataset = datasets.FashionMNIST(
    root="./data", train=False, download=True, transform=test_transform
)

print(f"Training samples : {len(train_dataset):,}")   # 60,000
print(f"Test samples     : {len(test_dataset):,}")    # 10,000

# ── 4. DataLoaders ────────────────────────────────────────────────────────────
BATCH_SIZE  = 64
NUM_WORKERS = 0   # set to 0 if you hit multiprocessing issues on Windows

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),   # faster GPU transfer when available
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)

print(f"Train batches : {len(train_loader)}")         # 938
print(f"Test batches  : {len(test_loader)}")          # 157

# ── 5. Sanity-check one batch ─────────────────────────────────────────────────
images, labels = next(iter(train_loader))
print(f"\nBatch shape  : {images.shape}")             # (64, 1, 28, 28)
print(f"Pixel mean   : {images.mean():.4f}")          # ≈ 0.0 after normalisation
print(f"Pixel std    : {images.std():.4f}")           # ≈ 1.0 after normalisation
print(f"Label sample : {labels[:8].tolist()}")

# ── 6. Visualisation — raw samples ───────────────────────────────────────────
def denormalise(tensor, mean=FMNIST_MEAN, std=FMNIST_STD):
    """Undo normalisation for display."""
    t = tensor.clone()
    t = t * std[0] + mean[0]
    return t.clamp(0, 1)

def show_samples(loader, n_rows=2, n_cols=8, title="Fashion-MNIST samples"):
    images, labels = next(iter(loader))
    n = n_rows * n_cols

    fig = plt.figure(figsize=(n_cols * 1.4, n_rows * 1.8))
    fig.suptitle(title, fontsize=13, y=1.01)
    gs = gridspec.GridSpec(n_rows, n_cols, hspace=0.05, wspace=0.05)

    for i in range(n):
        ax = fig.add_subplot(gs[i])
        img = denormalise(images[i]).squeeze().numpy()
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(CLASS_NAMES[labels[i].item()], fontsize=7, pad=2)
        ax.axis("off")

    plt.savefig("step2_samples.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved → step2_samples.png")

# ── 7. Visualisation — class distribution ────────────────────────────────────
def show_class_distribution(dataset, title="Class distribution"):
    counts = torch.zeros(10, dtype=torch.int)
    for _, label in dataset:
        counts[label] += 1

    fig, ax = plt.subplots(figsize=(10, 3.5))
    bars = ax.bar(CLASS_NAMES, counts.numpy(), color="#4a90d9", edgecolor="white", linewidth=0.5)
    ax.set_title(title, fontsize=12)
    ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max().item() * 1.15)
    ax.tick_params(axis="x", rotation=35)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 40,
                str(count.item()), ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig("step2_distribution.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved → step2_distribution.png")

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    show_samples(train_loader, title="Training samples (after augmentation + normalisation)")
    show_class_distribution(train_dataset, title="Training set — class distribution")