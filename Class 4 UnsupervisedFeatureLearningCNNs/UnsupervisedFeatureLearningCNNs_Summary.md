# Unsupervised Feature Learning with CNNs: Complete Guide & Code Walkthrough

**Course**: MO433 - Unsupervised Learning (IC-UNICAMP)  
**Instructor**: Prof. Alexandre Xavier Falcão  
**Location**: `UnsupervisedFeatureLearningCNNs/`

---

## 📌 Executive Summary

Unsupervised Feature Learning aims to learn a mapping function (encoder) $f_\theta: \mathbb{R}^n \rightarrow \mathbb{R}^d$ that transforms high-dimensional inputs $\mathbf{x}$ into compact, meaningful representations $\mathbf{z}$ ($d \ll n$) without human annotations.

```
                              Unsupervised Feature Learning
                                           │
            ┌──────────────────────────────┴──────────────────────────────┐
            ▼                                                             ▼
  Generative Approaches                                       Discriminative / SSL Approaches
  (Reconstruct Input x̂ ≈ x)                                  (Learn Invariance Across Views)
   • Simple MLP Autoencoder (Code 1)                           • SimCLR: Contrastive (Code 3)
   • Conv Autoencoder (Code 2)                                 • BYOL: Online + Target EMA (Code 4)
                                                               • DINO: Self-Distillation (Code 5 & 6)
                                                               • LeJEPA: SIGReg Gaussian Matching (Code 7)
```

---

## 1. Generative Approaches (Autoencoders)

Generative models force a neural network to compress the input through a bottleneck and then reconstruct the original image pixels.

---

### 1.1 Simple Dense Autoencoder (`code1-simple_autoencoder.py`)

#### 💡 Concept & Architecture
The input image vector $\mathbf{x} \in \mathbb{R}^{784}$ (flattened $28 \times 28$ image) is compressed into a low-dimensional bottleneck representation $\mathbf{z} \in \mathbb{R}^d$ ($d \in \{2, 3, 10, 50\}$) via dense layers, and reconstructed back to $\hat{\mathbf{x}} \in \mathbb{R}^{784}$.

#### 📐 Mathematical Loss
$$\mathcal{L}_{\text{MSE}} = \frac{1}{N} \sum_{i=1}^N \|\mathbf{x}_i - \hat{\mathbf{x}}_i\|^2_2$$

#### 💻 Key Code Snippet
```python
import torch
import torch.nn as nn

class SimpleAutoEncoder(nn.Module):
    def __init__(self, latent_dim=10):
        super().__init__()
        # Encoder: 784 -> 128 -> latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(True),
            nn.Linear(128, latent_dim)
        )
        # Decoder: latent_dim -> 128 -> 784
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(True),
            nn.Linear(128, 28 * 28),
            nn.Tanh()
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten 2D image to 1D vector
        z = self.encoder(x)         # Latent representation
        x_hat = self.decoder(z)     # Reconstructed image
        return x_hat, z

# Reconstruction Loss
criterion = nn.MSELoss()
loss = criterion(x_hat, x.view(x.size(0), -1))
```

---

### 1.2 Convolutional Autoencoder (`code2-conv_autoencoder.py`)

#### 💡 Concept & Architecture
Dense autoencoders flatten 2D spatial structures into 1D vectors, losing spatial correlation. A **Convolutional Autoencoder (ConvAE)** uses 2D spatial Convolutions for downsampling and **Transposed Convolutions** for upsampling.

#### 💻 Key Code Snippet
```python
class ConvAutoEncoder(nn.Module):
    def __init__(self, latent_dim=10):
        super().__init__()
        # Conv Encoder: (1, 28, 28) -> (16, 14, 14) -> (32, 7, 7) -> latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),  # 14x14
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), # 7x7
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, latent_dim)
        )
        # Transposed Conv Decoder
        self.decoder_input = nn.Linear(latent_dim, 32 * 7 * 7)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        d_in = self.decoder_input(z).view(-1, 32, 7, 7)
        x_hat = self.decoder(d_in)
        return x_hat, z
```

---

## 2. Self-Supervised Learning (SSL) & Non-Generative Representation Learning

Instead of reconstructing pixels, **Self-Supervised Learning** creates artificial prediction tasks across different augmented views of images.

The central challenge in SSL is **Representation Collapse** (where the network outputs a trivial constant vector for all inputs). Different methods use different mechanisms to prevent collapse.

---

### 2.1 SimCLR: Contrastive Learning (`code3-simclr_unsupfeatlearn.py`)

#### 💡 Concept & Collapse Prevention
SimCLR creates two augmented views $(\tilde{\mathbf{x}}_i, \tilde{\mathbf{x}}_j)$ for each image. It uses **negative sample repulsion** to attract positive pairs while pushing all other images in the mini-batch apart.

#### 📐 Loss Function (NT-Xent / InfoNCE)
$$\mathcal{L}_{i,j} = -\log \frac{\exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_j)/\tau)}{\sum_{k=1}^{2N} \mathbb{I}_{[k \neq i]} \exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_k)/\tau)}$$

#### 💻 Key Code Snippet
```python
import torch.nn.functional as F

def info_nce_loss(z_i, z_j, temperature=0.5):
    """
    z_i, z_j: Normalized embeddings from views 1 and 2 (batch_size, dim)
    """
    batch_size = z_i.shape[0]
    representations = torch.cat([z_i, z_j], dim=0)  # (2*N, dim)
    
    # Compute Cosine Similarity Matrix
    similarity_matrix = F.cosine_similarity(
        representations.unsqueeze(1), representations.unsqueeze(0), dim=2
    )
    
    # Positive pairs: (i, i+N) and (i+N, i)
    sim_ij = torch.diag(similarity_matrix, batch_size)
    sim_ji = torch.diag(similarity_matrix, -batch_size)
    positives = torch.cat([sim_ij, sim_ji], dim=0)
    
    # Mask out self-similarity
    mask = ~torch.eye(2 * batch_size, dtype=torch.bool, device=z_i.device)
    negatives = similarity_matrix[mask].view(2 * batch_size, -1)
    
    # InfoNCE Logits
    logits = torch.cat([positives.unsqueeze(1), negatives], dim=1) / temperature
    labels = torch.zeros(2 * batch_size, dtype=torch.long, device=z_i.device)
    
    return F.cross_entropy(logits, labels)
```

---

### 2.2 BYOL: Bootstrap Your Own Latent (`code4-byol_unsupfeatlearn.py`)

#### 💡 Concept & Collapse Prevention
BYOL eliminates negative pairs. It maintains two networks:
1. **Online Network**: Encoder + Projector + **Predictor Head** $q_\theta$ (updated via gradient descent).
2. **Target Network**: Encoder + Projector (updated via **Exponential Moving Average - EMA** of Online weights: $\xi \leftarrow \tau \xi + (1-\tau)\theta$).

Collapse is prevented by the **Predictor Head** on the online branch and **Gradient Stop** on the target branch.

#### 💻 Key Code Snippet
```python
# Online and Target Networks
online_network = EncoderProjectorPredictor()
target_network = EncoderProjector()  # No Predictor!

# EMA Update for Target Network
@torch.no_grad()
def update_target_network(online_net, target_net, tau=0.99):
    for param_o, param_t in zip(online_net.parameters(), target_net.parameters()):
        param_t.data = tau * param_t.data + (1 - tau) * param_o.data

# BYOL Loss Function (Normalized MSE / Cosine Distance)
def byol_loss(p_online, z_target):
    p_norm = F.normalize(p_online, dim=-1)
    z_norm = F.normalize(z_target.detach(), dim=-1)  # Stop Gradient on Target!
    return 2 - 2 * (p_norm * z_norm).sum(dim=-1).mean()
```

---

### 2.3 DINO: Self-Distillation (`code5-dino_unsupfeatlearn.py` & `code6-dino_multicrop_unsupfeatlearn.py`)

#### 💡 Concept & Collapse Prevention
DINO treats SSL as **Self-Distillation**: A **Student network** predicts the Softmax probability output of a **Teacher network** (updated via EMA).

Collapse is prevented by two operations:
1. **Centering**: Subtracts a running center vector $c$ from teacher outputs to prevent one dimension from dominating.
2. **Sharpening**: Uses a lower Softmax temperature $\tau_t < \tau_s$ for the teacher to prevent uniform distribution collapse.

#### 📐 DINO Loss Snippet
```python
class DINOLoss(nn.Module):
    def __init__(self, out_dim, teacher_temp=0.04, student_temp=0.1, center_momentum=0.9):
        super().__init__()
        self.teacher_temp = teacher_temp
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, student_output, teacher_output):
        # Student probabilities
        student_out = student_output / self.student_temp
        student_probs = F.log_softmax(student_out, dim=-1)
        
        # Teacher probabilities (Centered + Sharpened)
        teacher_out = F.softmax((teacher_output - self.center) / self.teacher_temp, dim=-1).detach()
        
        # Cross-Entropy Loss
        loss = -torch.sum(teacher_probs * student_probs, dim=-1).mean()
        
        # Update Running Center
        self.update_center(teacher_output)
        return loss

    @torch.no_grad()
    def update_center(self, teacher_output):
        batch_center = torch.mean(teacher_output, dim=0, keepdim=True)
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)
```

---

### 2.4 LeJEPA: Lean Joint-Embedding Predictive Architecture (`code7-lejepa_unsupfeatlearn.py`)

#### 💡 Concept & Theoretical Grounding (Balestriero & LeCun 2025)
LeJEPA is a **heuristics-free** SSL architecture:
- **No Teacher Network**
- **No EMA**
- **No Predictor Head**
- **No Negative Samples**

It uses a **single Siamese Encoder** for all augmented views of an image. Loss combines **Invariance Loss** (views should predict the mean embedding of the image) with **SIGReg** (Sketched Isotropic Gaussian Regularization via Epps-Pulley test statistic).

#### 📐 Loss Formula
$$\mathcal{L}_{\text{LeJEPA}} = \text{Invariance Loss} + \lambda \cdot \text{SIGReg}$$

#### 💻 Key Code Snippet
```python
def sigreg_loss(z, n_projections=256):
    """
    SIGReg: Projects embeddings z onto random 1D directions and evaluates
    Epps-Pulley statistic against standard Normal N(0, I).
    """
    batch_size, dim = z.shape
    # Generate random unit directions
    projections = torch.randn(dim, n_projections, device=z.device)
    projections = F.normalize(projections, dim=0)
    
    # 1D Projections: (batch_size, n_projections)
    z_proj = torch.matmul(z, projections)
    
    # Epps-Pulley Characteristic Function Statistic vs N(0, 1)
    t = torch.linspace(0.1, 3.0, 30, device=z.device).unsqueeze(1).unsqueeze(2)
    emp_cf_real = torch.cos(t * z_proj.unsqueeze(0)).mean(dim=1)
    target_cf_real = torch.exp(-0.5 * t.squeeze(2)**2)
    
    sigreg_stat = torch.mean((emp_cf_real - target_cf_real)**2)
    return sigreg_stat

# LeJEPA Combined Loss
def lejepa_loss(z_views, lambda_reg=1.0):
    # z_views: (num_views, batch_size, dim)
    z_mean = z_views.mean(dim=0, keepdim=True)
    invariance_loss = F.mse_loss(z_views, z_mean.expand_as(z_views))
    
    # Flatten all view embeddings for SIGReg regularization
    z_all = z_views.reshape(-1, z_views.shape[-1])
    reg_loss = sigreg_loss(z_all)
    
    return invariance_loss + lambda_reg * reg_loss
```

---

## 📊 Summary & Comparison Matrix

| Algorithm | Script | Architecture | Loss Function | Collapse Prevention Mechanism | Primary Benefit |
| --- | --- | --- | --- | --- | --- |
| **Dense Autoencoder** | `code1` | Encoder-Decoder MLP | MSE Reconstruction | Latent Bottleneck Size | Simple baseline, data compression |
| **Conv Autoencoder** | `code2` | Conv2D + ConvTranspose2D | MSE Reconstruction | Spatial Bottleneck | Spatial feature extraction for images |
| **SimCLR** | `code3` | Single Encoder + Projector | InfoNCE / NT-Xent | Negative Sample Repulsion | Simple contrastive formulation |
| **BYOL** | `code4` | Online + Target (EMA) + Predictor | Normalized MSE | Predictor Head + Target EMA Stop-Grad | High performance without negative pairs |
| **DINO** | `code5` | Student + Teacher (EMA) | Cross-Entropy | Centering + Softmax Sharpening | Outstanding linear probing & self-attention maps |
| **DINO Multi-Crop** | `code6` | Student + Teacher + Multi-Crop | Cross-Entropy | Centering + Sharpening | Multi-scale global & local visual features |
| **LeJEPA** | `code7` | Single Siamese Encoder | Invariance + SIGReg | SIGReg (Epps-Pulley Gaussian Matching) | No teacher/EMA heuristics, provable theory |

---

## 🚀 How to Run All Examples

Launch JupyterLab or execute scripts directly:
```bash
conda activate mo433

# Run master notebook interactively:
jupyter lab UnsupervisedFeatureLearningCNNs/UnsupervisedFeatureLearningCNNs_All_Examples.ipynb
```
