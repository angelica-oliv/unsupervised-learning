#!/usr/bin/env python
# coding: utf-8

# LeJEPA (Lean Joint-Embedding Predictive Architecture) - Implementation
# Balestriero & LeCun, "LeJEPA: Provable and Scalable Self-Supervised
# Learning Without the Heuristics", arXiv:2511.08544 (2025).
#
# LeJEPA learns visual representations with a SINGLE siamese encoder:
# - No teacher/target network, no EMA, no stop-gradient, no predictor.
# - V augmented views of each image share the SAME encoder weights.
# - Invariance loss: every view's embedding should predict the mean
#   embedding of the (global) views of the same image.
# - SIGReg (Sketched Isotropic Gaussian Regularization): random 1D
#   projections of the embeddings are tested against a standard Normal
#   using the Epps-Pulley characteristic-function statistic, pushing the
#   embedding distribution towards an isotropic Gaussian - the provably
#   optimal distribution for downstream linear/nonlinear probing.
# - A single trade-off hyperparameter lambda balances the two terms.
#

import torch
from torch import nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch_snippets import *
from torchvision.datasets import MNIST
from torchvision import transforms
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch_snippets.torch_loader import Report
import umap
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.cluster import KMeans

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Base transform for data loading (no augmentation here)
base_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

trn_ds = MNIST('./data/', transform=base_transform, train=True, download=True)
val_ds = MNIST('./data/', transform=base_transform, train=False, download=True)

batch_size = 128
trn_dl = DataLoader(trn_ds, batch_size=batch_size, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)


# Helper function to create the (single, shared) encoder
def create_encoder(input_channels=1):
    """Create encoder architecture (identical to the SimCLR/BYOL/DINO ones)"""
    return nn.Sequential(
        nn.Conv2d(input_channels, 32, 3, stride=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(True),
        nn.MaxPool2d(2, stride=2),
        nn.Conv2d(32, 64, 3, stride=2, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(True),
        nn.MaxPool2d(2, stride=1)
    )

def create_embedding_head(feature_dim, embedding_dim=128):
    """Single linear embedding layer.

    Unlike SimCLR's nonlinear projector, BYOL's projector+predictor, or
    DINO's projector+softmax, LeJEPA needs no predictor and no nonlinear
    projection head: a single linear layer (or even the raw backbone
    features) is enough, since SIGReg directly regularizes the embedding
    distribution the downstream task will see.
    """
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(feature_dim, embedding_dim)
    )


class LeJEPAModel(nn.Module):
    def __init__(self, input_channels=1, embedding_dim=128):
        super().__init__()

        # For MNIST: 64 * 2 * 2 = 256
        self.feature_dim = 64 * 2 * 2
        self.embedding_dim = embedding_dim

        # SINGLE SIAMESE ENCODER (shared weights across all views)
        self.encoder = create_encoder(input_channels)
        self.embed_head = create_embedding_head(self.feature_dim, embedding_dim)

        print("LeJEPA Model initialized:")
        print(f"  - Single encoder + linear embedding head (shared across all views)")
        print(f"  - No target/teacher network, no EMA, no stop-gradient, no predictor")
        print(f"  - Feature dimension: {self.feature_dim}")
        print(f"  - Embedding dimension: {embedding_dim}")

    def forward(self, views):
        """views: list of V tensors, each (B, C, H, W). Same encoder for all."""
        embeddings = [self.embed_head(self.encoder(v)) for v in views]
        return torch.stack(embeddings, dim=0)  # (V, B, K)

    def encode_only(self, x):
        """Extract backbone features only (for representation learning evaluation)"""
        return self.encoder(x)

# Create model
model = LeJEPAModel(input_channels=1, embedding_dim=128).to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"\nModel Parameters:")
print(f"  Total (and trainable) parameters: {total_params:,}")
print(f"  (100% trainable: there is no frozen/momentum branch in LeJEPA)")


# LeJEPA Data Augmentation
def get_lejepa_augmentation():
    """Augmentation pipeline for LeJEPA (same family used for SimCLR/BYOL/DINO)"""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomRotation(20),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x + 0.05 * torch.randn_like(x)),
        transforms.Lambda(lambda x: torch.clamp(x, 0, 1)),
        transforms.Normalize([0.5], [0.5])
    ])

def create_lejepa_views(batch, augment_fn, num_views=4):
    """Create V independently augmented views of each image (all treated as
    'global' views, i.e., V_g = V and V_l = 0 in the LeJEPA notation)."""
    views = [[] for _ in range(num_views)]

    for img in batch:
        img_denorm = (img * 0.5 + 0.5)  # Denormalize from [-1,1] to [0,1]
        for v in range(num_views):
            views[v].append(augment_fn(img_denorm[0]))

    return [torch.stack(v) for v in views]


# SIGReg: Sketched Isotropic Gaussian Regularization (Epps-Pulley statistic)
def sigreg_epps_pulley(z, global_step, num_slices=128, num_points=17, t_max=5.0):
    """
    Tests, along `num_slices` random unit directions, whether the 1D
    projections of the embeddings z (B, K) follow a standard Normal, using
    the Epps-Pulley characteristic-function statistic:

        EP(a) = N * int |ECF_{a^T z}(t) - phi_N(0,1)(t)|^2 w(t) dt

    with ECF the empirical characteristic function of the projected batch,
    phi_N(0,1)(t) = exp(-t^2/2) the target's characteristic function, and
    w(t) = phi_N(0,1)(t) the weighting window. The integral is approximated
    with a trapezoidal rule (mirrors the paper's Algorithm 1).
    """
    B, K = z.shape
    g = torch.Generator(device=z.device)
    g.manual_seed(global_step)

    # Random unit-norm sketching directions
    A = torch.randn(K, num_slices, generator=g, device=z.device)
    A = A / A.norm(p=2, dim=0, keepdim=True)

    # Quadrature grid and target characteristic function of N(0, 1)
    t = torch.linspace(-t_max, t_max, num_points, device=z.device)
    phi = torch.exp(-0.5 * t ** 2)

    # Project embeddings onto the random directions
    proj = z @ A                                  # (B, num_slices)
    xt = proj.unsqueeze(-1) * t                    # (B, num_slices, num_points)
    ecf = torch.exp(1j * xt).mean(dim=0)            # empirical CF: (num_slices, num_points)

    err = (ecf - phi).abs().pow(2) * phi            # weighted squared error
    stat = torch.trapz(err, t, dim=-1) * B           # integrate over t, scale by batch size

    return stat.mean()                               # average over the M sketching directions


# LeJEPA Loss Function
def lejepa_loss(embeddings, global_step, lambd=0.05, num_slices=128):
    """
    embeddings: (V, B, K) tensor stacking the V views' embeddings.

    L_LeJEPA = (1 - lambda) * L_pred  +  lambda * L_SIGReg

    L_pred is the invariance term: every view should predict the mean
    embedding (centroid) across the (global) views of the same image -
    this REPLACES the learned predictor network used by BYOL/DINO.
    L_SIGReg pushes each view's embedding distribution towards an
    isotropic Gaussian, preventing collapse without stop-gradient,
    teacher-student networks, or momentum encoders.
    """
    V, B, K = embeddings.shape

    centers = embeddings.mean(dim=0, keepdim=True)          # (1, B, K)
    pred_loss = (centers - embeddings).pow(2).mean()

    sigreg_loss = torch.stack([
        sigreg_epps_pulley(embeddings[v], global_step, num_slices=num_slices)
        for v in range(V)
    ]).mean()

    total_loss = (1 - lambd) * pred_loss + lambd * sigreg_loss

    return total_loss, pred_loss, sigreg_loss


# Training Functions
def train_batch_lejepa(data, model, optimizer, augment_fn, global_step, num_views=4, lambd=0.05):
    model.train()
    data = data.to(device)

    views = create_lejepa_views(data, augment_fn, num_views)
    views = [v.to(device) for v in views]

    optimizer.zero_grad()

    embeddings = model(views)  # (V, B, K)
    loss, pred_loss, sigreg_loss = lejepa_loss(embeddings, global_step, lambd=lambd)

    loss.backward()

    # Gradient clipping (no momentum schedule needed - unlike BYOL/DINO)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)

    optimizer.step()

    return loss, pred_loss, sigreg_loss

@torch.no_grad()
def validate_batch_lejepa(data, model, augment_fn, global_step, num_views=4, lambd=0.05):
    model.eval()
    data = data.to(device)

    views = create_lejepa_views(data, augment_fn, num_views)
    views = [v.to(device) for v in views]

    embeddings = model(views)
    loss, pred_loss, sigreg_loss = lejepa_loss(embeddings, global_step, lambd=lambd)

    return loss, pred_loss, sigreg_loss


# Model Setup and Training
model = LeJEPAModel(input_channels=1, embedding_dim=128).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.04)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)

augment_fn = get_lejepa_augmentation()

num_epochs = 8
num_views = 4      # V_g = 4, V_l = 0 (all views treated as global, cf. Section 5.1 of the paper)
lambd = 0.05        # single trade-off hyperparameter (paper's recommended default)
log = Report(num_epochs)

print(f"\nStarting LeJEPA training on {device}...")
print(f"Training samples: {len(trn_ds)}")
print(f"Validation samples: {len(val_ds)}")
print(f"Batch size: {batch_size}")
print(f"Views per image (V): {num_views}")
print(f"Trade-off lambda: {lambd}")
print(f"Learning rate: {optimizer.param_groups[0]['lr']}")
print("="*60)

global_step = 0
for epoch in range(num_epochs):
    print(f"\nEpoch {epoch+1}/{num_epochs}")

    # Training
    epoch_losses, epoch_pred, epoch_sigreg = [], [], []
    N = len(trn_dl)
    for ix, (data, _) in enumerate(trn_dl):
        loss, pred_loss, sigreg_loss = train_batch_lejepa(
            data, model, optimizer, augment_fn, global_step, num_views, lambd)
        epoch_losses.append(loss.item())
        epoch_pred.append(pred_loss.item())
        epoch_sigreg.append(sigreg_loss.item())
        log.record(pos=(epoch + (ix+1)/N), trn_loss=loss,
                   trn_pred=pred_loss, trn_sigreg=sigreg_loss, end='\r')
        global_step += 1

    avg_train_loss = np.mean(epoch_losses)
    print(f"  Average training loss: {avg_train_loss:.4f} "
          f"(pred: {np.mean(epoch_pred):.4f}, SIGReg: {np.mean(epoch_sigreg):.4f})")

    # Validation
    val_losses = []
    N = len(val_dl)
    for ix, (data, _) in enumerate(val_dl):
        loss, pred_loss, sigreg_loss = validate_batch_lejepa(
            data, model, augment_fn, global_step, num_views, lambd)
        val_losses.append(loss.item())
        log.record(pos=(epoch + (ix+1)/N), val_loss=loss, end='\r')

    avg_val_loss = np.mean(val_losses)
    print(f"  Average validation loss: {avg_val_loss:.4f}")

    scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']
    print(f"  Current learning rate: {current_lr:.2e}")

    log.report_avgs(epoch+1)

print("\n" + "="*60)
print("LeJEPA TRAINING COMPLETED!")
print("="*60)
print("Architecture Summary:")
print("✓ Single siamese encoder shared by all views (no target network)")
print("✓ No EMA / momentum updates, no stop-gradient, no predictor network")
print("✓ Invariance loss: each view predicts the mean embedding directly")
print("✓ SIGReg (Epps-Pulley): drives embeddings towards isotropic Gaussian")
print("✓ Single trade-off hyperparameter lambda")
print("="*60)


# Plot Training Progress
log.plot_epochs(log=True)


# Sample Augmentations Visualization
print("\nVisualizing LeJEPA augmentations...")
sample_data, _ = next(iter(val_dl))
sample_img = sample_data[0:1]

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
axes = axes.ravel()

original = (sample_img[0, 0] * 0.5 + 0.5)
axes[0].imshow(original.numpy(), cmap='gray')
axes[0].set_title('Original')
axes[0].axis('off')

for i in range(1, 10):
    aug_img = augment_fn((sample_img[0, 0] * 0.5 + 0.5))
    if len(aug_img.shape) == 3:
        aug_display = (aug_img[0] * 0.5 + 0.5)
    else:
        aug_display = (aug_img * 0.5 + 0.5)

    axes[i].imshow(aug_display.numpy(), cmap='gray')
    axes[i].set_title(f'View {i}')
    axes[i].axis('off')

plt.suptitle('LeJEPA Data Augmentations (views share one encoder)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('./figs/lejepa_augmentations.png', dpi=300, bbox_inches='tight')
plt.show()


# UMAP Projection Comparison Functions
def extract_data_for_comparison(model, dataloader, max_samples=2000):
    """Extract raw data, latent features, and labels"""
    model.eval()

    raw_data = []
    latent_features = []
    labels = []

    print("Extracting data for UMAP comparison...")

    with torch.no_grad():
        samples_collected = 0
        for data, label in dataloader:
            if samples_collected >= max_samples:
                break

            data = data.to(device)

            raw_pixels = data.view(data.size(0), -1).cpu().numpy()
            raw_data.append(raw_pixels)

            # Latent features from the encoder (not the embedding head)
            latent = model.encode_only(data)
            latent_flat = latent.view(latent.size(0), -1).cpu().numpy()
            latent_features.append(latent_flat)

            labels.append(label.numpy())

            samples_collected += len(data)

    raw_data = np.vstack(raw_data)[:max_samples]
    latent_features = np.vstack(latent_features)[:max_samples]
    labels = np.hstack(labels)[:max_samples]

    print(f"Extracted {len(raw_data)} samples:")
    print(f"  Raw data shape: {raw_data.shape}")
    print(f"  Latent features shape: {latent_features.shape}")

    return raw_data, latent_features, labels

def apply_pca_reduction(data, n_components=50):
    """Apply PCA to reduce dimensionality"""
    print(f"Applying PCA reduction from {data.shape[1]} to {n_components} dimensions...")

    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    pca = PCA(n_components=n_components, random_state=42)
    data_pca = pca.fit_transform(data_scaled)

    explained_variance = pca.explained_variance_ratio_.sum()
    print(f"PCA explained variance ratio: {explained_variance:.3f}")

    return data_pca

def apply_umap_projection(features, method_name, n_neighbors=15, min_dist=0.1):
    """Apply UMAP to project features to 2D"""
    print(f"Applying UMAP projection for {method_name}...")

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=42,
        verbose=False
    )

    embedding = reducer.fit_transform(features_scaled)

    print(f"UMAP projection completed for {method_name}. Embedding shape: {embedding.shape}")
    return embedding

def calculate_metrics(embedding, labels, method_name):
    """Calculate clustering quality metrics"""
    silhouette = silhouette_score(embedding, labels)

    kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
    predicted_labels = kmeans.fit_predict(embedding)
    ari = adjusted_rand_score(labels, predicted_labels)

    print(f"{method_name}:")
    print(f"  Silhouette Score: {silhouette:.3f}")
    print(f"  Adjusted Rand Index: {ari:.3f}")

    return {'silhouette': silhouette, 'ari': ari}

def plot_umap_comparison(embeddings_dict, labels, latent_dim, save_path='./figs/lejepa_umap_comparison.png'):
    """Plot and save comparison of three UMAP projections"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    methods = ['Original Data (784D)', f'LeJEPA Encoder Features ({latent_dim}D)', 'PCA Reduced (50D)']

    for i, method in enumerate(methods):
        embedding = embeddings_dict[method]

        scatter = axes[i].scatter(
            embedding[:, 0],
            embedding[:, 1],
            c=labels,
            cmap='tab10',
            alpha=0.7,
            s=15
        )

        axes[i].set_title(method, fontsize=12, fontweight='bold')
        axes[i].set_xlabel('UMAP Component 1')
        axes[i].set_ylabel('UMAP Component 2')
        axes[i].grid(True, alpha=0.3)

        axes[i].set_xticks([])
        axes[i].set_yticks([])

    fig.subplots_adjust(right=0.85)
    cbar_ax = fig.add_axes([0.87, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(scatter, cax=cbar_ax, ticks=range(10))
    cbar.set_label('MNIST Digit Classes', fontsize=12)
    cbar.set_ticklabels([str(i) for i in range(10)])

    fig.suptitle('UMAP Projections Comparison: LeJEPA vs PCA',
                 fontsize=16, fontweight='bold', y=0.95)

    plt.tight_layout()
    plt.subplots_adjust(top=0.85)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"UMAP comparison plot saved as: {save_path}")

    plt.show()

    return fig

def plot_umap_projection_only(embedding, labels, save_path='./figs/lejepa_umap_projection.png'):
    """Standalone scatter of the LeJEPA encoder features' UMAP projection
    (for side-by-side comparison with SimCLR/BYOL/DINO projections)."""
    fig = plt.figure(figsize=(6, 6))
    scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap='tab10', alpha=0.7, s=15)
    plt.title('LeJEPA', fontsize=14, fontweight='bold')
    plt.xticks([])
    plt.yticks([])
    plt.colorbar(scatter, ticks=range(10), label='MNIST Digit Classes')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"UMAP projection plot saved as: {save_path}")
    plt.show()


# Main UMAP Analysis
print("\n" + "="*60)
print("UMAP PROJECTIONS COMPARISON: LeJEPA ANALYSIS")
print("="*60)

raw_data, latent_features, labels = extract_data_for_comparison(model, val_dl, max_samples=2000)

latent_dim = latent_features.shape[1]
print(f"LeJEPA encoder latent dimension: {latent_dim}")
print(f"Using PCA with fixed 50 dimensions for fair comparison")

pca_features = apply_pca_reduction(raw_data, n_components=50)

print("\n" + "="*40)
print("APPLYING UMAP PROJECTIONS")
print("="*40)

embeddings = {}
embeddings['Original Data (784D)'] = apply_umap_projection(raw_data, 'Original Data')
embeddings[f'LeJEPA Encoder Features ({latent_dim}D)'] = apply_umap_projection(latent_features, 'LeJEPA Encoder Features')
embeddings['PCA Reduced (50D)'] = apply_umap_projection(pca_features, 'PCA Reduced')

print("\n" + "="*40)
print("CREATING COMPARISON VISUALIZATION")
print("="*40)

fig = plot_umap_comparison(embeddings, labels, latent_dim)
plot_umap_projection_only(embeddings[f'LeJEPA Encoder Features ({latent_dim}D)'], labels)

print("\n" + "="*40)
print("CLUSTERING QUALITY METRICS COMPARISON")
print("="*40)

metrics = {}
for method, embedding in embeddings.items():
    metrics[method] = calculate_metrics(embedding, labels, method)

print("\n" + "="*40)
print("SUMMARY COMPARISON")
print("="*40)

print(f"{'Method':<40} {'Silhouette':<12} {'ARI':<8}")
print("-" * 60)
for method, metric in metrics.items():
    print(f"{method:<40} {metric['silhouette']:<12.3f} {metric['ari']:<8.3f}")

best_silhouette = max(metrics.keys(), key=lambda x: metrics[x]['silhouette'])
best_ari = max(metrics.keys(), key=lambda x: metrics[x]['ari'])

print(f"\nBest cluster separation (Silhouette): {best_silhouette}")
print(f"Best label agreement (ARI): {best_ari}")

print("\n" + "="*40)
print("ANALYSIS INSIGHTS")
print("="*40)
print("• Original Data (784D): Raw pixel intensities, high-dimensional")
print(f"• LeJEPA Encoder Features ({latent_dim}D): Isotropic-Gaussian-regularized features from the SHARED encoder")
print("• PCA Reduced (50D): Linear dimensionality reduction preserving variance")
print("\nHigher metrics indicate better separation of digit classes.")
print("LeJEPA learns representations via a single siamese encoder,")
print("regularized by SIGReg (Epps-Pulley) instead of teacher-student/EMA tricks.")

print(f"\nVisualization saved as: ./figs/lejepa_umap_comparison.png")


# t-SNE Comparison with LeJEPA Features
print("\n" + "="*40)
print("ADDITIONAL t-SNE VISUALIZATION")
print("="*40)

latent_vectors = []
classes = []

for im, clss in val_dl:
    im = im.to(device)
    latent_vectors.append(model.encode_only(im).view(len(im), -1))
    classes.extend(clss)

latent_vectors = torch.cat(latent_vectors).cpu().detach().numpy()

from sklearn.manifold import TSNE
tsne = TSNE(n_components=2, random_state=42)
clustered = tsne.fit_transform(latent_vectors)

fig = plt.figure(figsize=(12, 10))
cmap = plt.get_cmap('Spectral', 10)
plt.scatter(*zip(*clustered), c=classes, cmap=cmap, alpha=0.7, s=20)
plt.colorbar(drawedges=True)
plt.title('t-SNE Projection of LeJEPA Encoder Features', fontsize=14, fontweight='bold')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')
plt.savefig('./figs/lejepa_tsne.png', dpi=300, bbox_inches='tight')
plt.show()

print("t-SNE visualization saved as: ./figs/lejepa_tsne.png")

print("\n" + "="*50)
print("LeJEPA ANALYSIS COMPLETE!")
print("="*50)
print("LeJEPA has learned representations through a lean, theory-grounded objective:")
print("• A single siamese encoder (shared weights) - no teacher/target network")
print("• No EMA, no stop-gradient, no learned predictor")
print("• Invariance loss aligns each view with the views' mean embedding")
print("• SIGReg (Epps-Pulley test) enforces isotropic Gaussian embeddings,")
print("  which is the provably optimal distribution for downstream probing")
print("• A single hyperparameter (lambda) controls the prediction/SIGReg trade-off")
print("="*50)
