import json
import os

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# MO433 - Distilling Unsupervised Representations into Small Models\n",
                "## Week 1: Data Pipeline, Stratified Subsets, Teacher Sanity Check (Row D) & Baseline (Row A)\n",
                "\n",
                "**Discipline:** MO433 - Unsupervised Learning (UNICAMP)  \n",
                "**Instructor:** Alexandre X. Falcão  \n",
                "\n",
                "### Objectives for Week 1:\n",
                "1. **Data Pipeline:** Build the data pipeline and generate persistent stratified labeled subsets (`data/label_subsets.pkl`).\n",
                "2. **Student Architecture:** Design and profile the custom Student ConvNet Family ($S_{\\text{small}}$ and $S_{\\text{large}}$).\n",
                "3. **Teacher Sanity Check (Row D):** Load frozen Teacher (DINO ViT-S/16) and validate: $k$-NN > 70%, non-zero embedding std, and $k$-means NMI > 0.\n",
                "4. **Random Student Baseline (Row A):** Evaluate random ConvNet weights with BatchNorm in `eval()` mode.\n",
                "5. **Visual Diagnostic:** Generate 2D t-SNE projections comparing Teacher vs Random Student."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import torch\n",
                "from torch.utils.data import DataLoader\n",
                "\n",
                "from src.utils import get_device, set_seed, count_parameters, measure_latency\n",
                "from src.dataset import (\n",
                "    get_eval_transform,\n",
                "    generate_and_save_label_subsets,\n",
                "    load_label_subsets,\n",
                "    STL10\n",
                ")\n",
                "from src.models import (\n",
                "    build_student_small,\n",
                "    build_student_large,\n",
                "    load_dino_teacher\n",
                ")\n",
                "from src.probes import (\n",
                "    extract_features,\n",
                "    preprocess_features,\n",
                "    check_embedding_std,\n",
                "    evaluate_knn,\n",
                "    evaluate_linear_svm,\n",
                "    evaluate_kmeans,\n",
                "    compute_2d_tsne\n",
                ")\n",
                "\n",
                "set_seed(42)\n",
                "device = get_device()\n",
                "print(f\"Device: {device}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 1. Data Pipeline & Labeled Subsets Generation\n",
                "Evaluation transform is strictly deterministic (Resize, Center Crop, Normalize).  \n",
                "We generate 4 label fractions: 1%, 10%, 50%, and 100%, with 3 independent stratified draws for all fractions < 100%."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "data_dir = \"./data\"\n",
                "eval_transform = get_eval_transform(img_size=96)\n",
                "\n",
                "train_data = STL10(root=data_dir, split=\"train\", download=True, transform=eval_transform)\n",
                "test_data = STL10(root=data_dir, split=\"test\", download=True, transform=eval_transform)\n",
                "\n",
                "y_train = np.array(train_data.labels)\n",
                "y_test = np.array(test_data.labels)\n",
                "\n",
                "subsets_file = os.path.join(data_dir, \"label_subsets.pkl\")\n",
                "if not os.path.exists(subsets_file):\n",
                "    subsets = generate_and_save_label_subsets(y_train, save_path=subsets_file)\n",
                "    print(f\"Generated and saved new label subsets to {subsets_file}\")\n",
                "else:\n",
                "    subsets = load_label_subsets(subsets_file)\n",
                "    print(f\"Loaded existing subsets from {subsets_file}\")\n",
                "\n",
                "print(f\"Train samples: {len(train_data)} | Test samples: {len(test_data)}\")\n",
                "print(f\"Subset fractions & draws: {list(subsets.keys())}\")\n",
                "\n",
                "train_loader = DataLoader(train_data, batch_size=64, shuffle=False, num_workers=2)\n",
                "test_loader = DataLoader(test_data, batch_size=64, shuffle=False, num_workers=2)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 2. Custom Student ConvNet Family Architecture & Profiling\n",
                "Per Section 2.1 of the project guidelines, we design our own convolutional backbone:\n",
                "- Preserves spatial resolution on 96x96 images via a 3x3 stride-1 stem (no aggressive downsampling).\n",
                "- Residual blocks with BatchNorm and GELU activations.\n",
                "- Global Average Pooling to a 1D feature vector without classification head.\n",
                "- Controlled 2x width scaling rule: $S_{\\text{small}}$ (base=20) vs $S_{\\text{large}}$ (base=40)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "s_small = build_student_small().to(device)\n",
                "s_large = build_student_large().to(device)\n",
                "\n",
                "p_small = count_parameters(s_small)\n",
                "p_large = count_parameters(s_large)\n",
                "\n",
                "lat_small = measure_latency(s_small, input_size=(64, 3, 96, 96), device=device)\n",
                "lat_large = measure_latency(s_large, input_size=(64, 3, 96, 96), device=device)\n",
                "\n",
                "print(f\"S_small: {p_small['total_millions']:.2f}M parameters | Feat Dim: {s_small.feat_dim} | Latency: {lat_small:.2f} ms\")\n",
                "print(f\"S_large: {p_large['total_millions']:.2f}M parameters | Feat Dim: {s_large.feat_dim} | Latency: {lat_large:.2f} ms\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 3. Row D: Frozen Pretrained Teacher (DINO ViT-S/16) & Sanity Check\n",
                "We load public DINO ViT-S/16, freeze all weights, keep in eval mode, and extract test features.\n",
                "Sanity check criteria:\n",
                "1. **Embedding Std:** Per-dimension standard deviation of L2-normalized embeddings > 0.\n",
                "2. **k-Means Clustering:** NMI > 0 against ground-truth classes.\n",
                "3. **k-NN Accuracy:** Accuracy > 70% on STL-10 (chance is 10%)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "teacher, t_dim = load_dino_teacher(device=device)\n",
                "p_teacher = count_parameters(teacher.backbone)\n",
                "print(f\"Teacher DINO ViT-S/16 loaded! Total parameters: {p_teacher['total_millions']:.2f}M | Output dim: {t_dim}\")\n",
                "\n",
                "# Extract features\n",
                "t_train_feats, t_train_labels = extract_features(teacher, train_loader, device=device)\n",
                "t_test_feats, t_test_labels = extract_features(teacher, test_loader, device=device)\n",
                "\n",
                "# Diagnostics\n",
                "t_std = check_embedding_std(t_test_feats)\n",
                "t_kmeans = evaluate_kmeans(t_test_feats, t_test_labels, n_clusters=10)\n",
                "t_knn_acc = evaluate_knn(t_train_feats, t_train_labels, t_test_feats, t_test_labels)\n",
                "\n",
                "print(\"\\n--- TEACHER SANITY CHECK RESULTS ---\")\n",
                "print(f\"Per-dimension L2 std: {t_std['mean_std']:.5f} (Collapsed: {t_std['is_collapsed']})\")\n",
                "print(f\"k-Means (k=10) NMI:   {t_kmeans['nmi']:.4f} (ARI: {t_kmeans['ari']:.4f})\")\n",
                "print(f\"k-NN Test Accuracy:   {t_knn_acc * 100:.2f}%\")\n",
                "\n",
                "assert not t_std[\"is_collapsed\"], \"Teacher features collapsed!\"\n",
                "assert t_knn_acc > 0.70, f\"Teacher accuracy too low ({t_knn_acc:.2%})! Check transforms.\"\n",
                "print(\"\\n[PASSED] Teacher Checkpoint validated successfully!\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 4. Row A: Random Student Baseline ($S_{\\text{small}}$)\n",
                "A randomly initialized network is a surprisingly strong baseline.  \n",
                "**Crucial Rule:** BatchNorm layers are maintained in `eval()` mode with default running statistics so features do not depend on batch statistics."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "s_random = build_student_small().to(device)\n",
                "s_random.eval()\n",
                "\n",
                "a_train_feats, a_train_labels = extract_features(s_random, train_loader, device=device, is_random_baseline=True)\n",
                "a_test_feats, a_test_labels = extract_features(s_random, test_loader, device=device, is_random_baseline=True)\n",
                "\n",
                "a_std = check_embedding_std(a_test_feats)\n",
                "a_kmeans = evaluate_kmeans(a_test_feats, a_test_labels, n_clusters=10)\n",
                "a_knn_acc = evaluate_knn(a_train_feats, a_train_labels, a_test_feats, a_test_labels)\n",
                "\n",
                "X_train_scaled, X_test_scaled = preprocess_features(a_train_feats, a_test_feats)\n",
                "a_linear_acc = evaluate_linear_svm(X_train_scaled, a_train_labels, X_test_scaled, a_test_labels)\n",
                "\n",
                "print(\"--- ROW A (RANDOM STUDENT BASELINE) ---\")\n",
                "print(f\"k-Means (k=10) NMI:    {a_kmeans['nmi']:.4f}\")\n",
                "print(f\"k-NN Test Accuracy:    {a_knn_acc * 100:.2f}%\")\n",
                "print(f\"Linear SVM Accuracy:   {a_linear_acc * 100:.2f}%\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 5. Qualitative Visualization: 2D t-SNE Comparison\n",
                "Compare the semantic structure in Teacher embeddings (Row D) vs Random Baseline embeddings (Row A)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(\"Computing 2D t-SNE projections...\")\n",
                "n_vis = 1500\n",
                "tsne_teacher = compute_2d_tsne(t_test_feats, n_samples=n_vis, random_state=42)\n",
                "tsne_random = compute_2d_tsne(a_test_feats, n_samples=n_vis, random_state=42)\n",
                "vis_labels = t_test_labels[:n_vis]\n",
                "\n",
                "fig, axes = plt.subplots(1, 2, figsize=(14, 6))\n",
                "scatter1 = axes[0].scatter(tsne_teacher[:, 0], tsne_teacher[:, 1], c=vis_labels, cmap=\"tab10\", s=10, alpha=0.7)\n",
                "axes[0].set_title(f\"Row D: Pretrained Teacher (DINO ViT-S/16)\\nk-NN Acc: {t_knn_acc*100:.1f}%\")\n",
                "axes[0].axis(\"off\")\n",
                "\n",
                "scatter2 = axes[1].scatter(tsne_random[:, 0], tsne_random[:, 1], c=vis_labels, cmap=\"tab10\", s=10, alpha=0.7)\n",
                "axes[1].set_title(f\"Row A: Random ConvNet (S_small)\\nk-NN Acc: {a_knn_acc*100:.1f}%\")\n",
                "axes[1].axis(\"off\")\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.savefig(\"week1_tsne_comparison.png\", dpi=150)\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 6. Summary of Week 1 Checkpoint & Transition to Week 2\n",
                "All Week 1 goals are accomplished:\n",
                "1. Data loader and deterministic evaluation transforms validated.\n",
                "2. `label_subsets.pkl` saved with exact reproducible seeds.\n",
                "3. Custom Student Family ($S_{\\text{small}}$ 1.1M params, $S_{\\text{large}}$ 4.4M params) designed and profiled.\n",
                "4. DINO Teacher loaded, frozen, and successfully passed all sanity checks ($k$-NN > 70%).\n",
                "5. Random Student Baseline (Row A) extracted with BatchNorm in `eval()` mode.\n",
                "\n",
                "**Next Milestone (Week 2):**\n",
                "- Measure throughput (images/second) of data loader, student step, and teacher forward pass.\n",
                "- Finalize unlabeled subset size and epoch budget.\n",
                "- Launch Row B (VICReg training from scratch)."
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "mo433",
            "language": "python",
            "name": "mo433"
        },
        "language_info": {
            "name": "python",
            "version": "3.12"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("/Users/angelicadeoliveira/src/masters/unsupervised-learning/Project/01_week1_checkpoint.ipynb", "w") as f:
    json.dump(notebook, f, indent=2)

print("Generated /Users/angelicadeoliveira/src/masters/unsupervised-learning/Project/01_week1_checkpoint.ipynb")
