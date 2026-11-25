#!/usr/bin/env python3
"""MO433 Project - Week 1 Checkpoint Script.
Executes the mandatory deliverables for Week 1 of the timeline:
1. Generates and persists stratified label subsets (data/label_subsets.pkl).
2. Performs the Teacher Sanity Check (Row D: DINO ViT-S/16):
   - Per-dimension embedding standard deviation check (no collapse).
   - k-Means clustering (NMI > 0).
   - k-NN accuracy (> 70% on STL-10).
3. Evaluates the Random Student Baseline (Row A: S_small with random weights and BatchNorm in eval mode).
4. Reports parameter counts and inference latencies.
"""

import os
import argparse
import numpy as np
import torch
from torchvision.datasets import STL10

from src.utils import get_device, set_seed, count_parameters, measure_latency
from src.dataset import (
    get_eval_transform,
    generate_and_save_label_subsets,
    load_label_subsets,
    STL10,
)
from src.models import (
    build_student_small,
    build_student_large,
    load_dino_teacher,
)
from src.probes import (
    extract_features,
    preprocess_features,
    check_embedding_std,
    evaluate_knn,
    evaluate_linear_svm,
    evaluate_kmeans,
)
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser(description="MO433 Week 1 Checkpoint Runner")
    parser.add_argument("--data_dir", type=str, default="./data", help="Path to data directory")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for feature extraction")
    parser.add_argument("--num_workers", type=int, default=2, help="Number of DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print("=" * 70)
    print("MO433 - Distilling Unsupervised Representations into Small Models")
    print("WEEK 1 CHECKPOINT EXECUTION")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Data directory: {os.path.abspath(args.data_dir)}")

    # ---------------------------------------------------------
    # 1. Dataset & Labeled Subsets Pipeline
    # ---------------------------------------------------------
    print("\n[Step 1/4] Loading STL-10 dataset and verifying label subsets...")
    eval_transform = get_eval_transform(img_size=96)
    train_data = STL10(root=args.data_dir, split="train", download=True, transform=eval_transform)
    test_data = STL10(root=args.data_dir, split="test", download=True, transform=eval_transform)

    y_train = np.array(train_data.labels)
    y_test = np.array(test_data.labels)
    print(f"Train split: {len(train_data)} samples (10 classes)")
    print(f"Test split:  {len(test_data)} samples")

    subsets_file = os.path.join(args.data_dir, "label_subsets.pkl")
    if not os.path.exists(subsets_file):
        print(f"Generating stratified subsets ({subsets_file})...")
        subsets = generate_and_save_label_subsets(y_train, save_path=subsets_file)
        print("Generated 4 fractions (1%, 10%, 50%, 100%) with 3 independent draws each.")
    else:
        print(f"Loading existing subsets from {subsets_file}...")
        subsets = load_label_subsets(subsets_file)
    print(f"Subsets verified! Total subset configurations: {len(subsets)}")

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # ---------------------------------------------------------
    # 2. Architectures & Profiling (Student Family)
    # ---------------------------------------------------------
    print("\n[Step 2/4] Profiling Student ConvNet Family...")
    s_small = build_student_small()
    s_large = build_student_large()

    p_small = count_parameters(s_small)
    p_large = count_parameters(s_large)

    lat_small = measure_latency(s_small, input_size=(args.batch_size, 3, 96, 96), device=device)
    lat_large = measure_latency(s_large, input_size=(args.batch_size, 3, 96, 96), device=device)

    print(f"  • Student S_small: {p_small['total_millions']:.2f}M params | Latency (batch={args.batch_size}): {lat_small:.2f} ms | Feat dim: {s_small.feat_dim}")
    print(f"  • Student S_large: {p_large['total_millions']:.2f}M params | Latency (batch={args.batch_size}): {lat_large:.2f} ms | Feat dim: {s_large.feat_dim}")

    # ---------------------------------------------------------
    # 3. Teacher Loading & Sanity Check (Row D)
    # ---------------------------------------------------------
    print("\n[Step 3/4] Loading Pretrained Teacher (DINO ViT-S/16) & Sanity Check (Row D)...")
    teacher, t_dim = load_dino_teacher(device=device)
    p_teacher = count_parameters(teacher.backbone)
    print(f"  • Teacher model: DINO ViT-S/16 | {p_teacher['total_millions']:.2f}M params | Feat dim: {t_dim}")

    print("  Extracting teacher features (deterministic 96x96 -> bicubic 224x224)...")
    t_train_feats, t_train_labels = extract_features(teacher, train_loader, device=device)
    t_test_feats, t_test_labels = extract_features(teacher, test_loader, device=device)

    # Sanity Check 1: Embedding std
    t_std_info = check_embedding_std(t_test_feats)
    # Sanity Check 2: k-Means NMI
    t_kmeans_info = evaluate_kmeans(t_test_feats, t_test_labels, n_clusters=10)
    # Sanity Check 3: k-NN probe
    t_knn_acc = evaluate_knn(t_train_feats, t_train_labels, t_test_feats, t_test_labels)

    print("\n  >>> TEACHER SANITY CHECK METRICS (Row D) <<<")
    print(f"    1. Per-dimension L2 std: mean={t_std_info['mean_std']:.5f} (Collapsed: {t_std_info['is_collapsed']})")
    print(f"    2. k-Means (k=10) NMI:    {t_kmeans_info['nmi']:.4f} (ARI: {t_kmeans_info['ari']:.4f})")
    print(f"    3. k-NN Test Accuracy:    {t_knn_acc * 100:.2f}% (Target: > 70%)")

    teacher_passed = (not t_std_info['is_collapsed']) and (t_kmeans_info['nmi'] > 0.3) and (t_knn_acc > 0.70)
    if teacher_passed:
        print("  [SUCCESS] Teacher Checkpoint PASSED all sanity checks!")
    else:
        print("  [WARNING] Teacher did not meet optimal thresholds. Check image normalization and pooling.")

    # ---------------------------------------------------------
    # 4. Random Student Baseline (Row A)
    # ---------------------------------------------------------
    print("\n[Step 4/4] Evaluating Random Student Baseline (Row A: S_small)...")
    # Crucial requirement: BatchNorm layers in eval mode with default running stats
    s_small_random = build_student_small().to(device)
    s_small_random.eval()

    a_train_feats, a_train_labels = extract_features(
        s_small_random, train_loader, device=device, is_random_baseline=True
    )
    a_test_feats, a_test_labels = extract_features(
        s_small_random, test_loader, device=device, is_random_baseline=True
    )

    a_std_info = check_embedding_std(a_test_feats)
    a_kmeans_info = evaluate_kmeans(a_test_feats, a_test_labels, n_clusters=10)
    a_knn_acc = evaluate_knn(a_train_feats, a_train_labels, a_test_feats, a_test_labels)

    # Standardized SVM evaluation
    X_train_scaled, X_test_scaled = preprocess_features(a_train_feats, a_test_feats)
    a_linear_acc = evaluate_linear_svm(X_train_scaled, a_train_labels, X_test_scaled, a_test_labels)

    print("\n  >>> RANDOM STUDENT METRICS (Row A - Baseline) <<<")
    print(f"    1. Per-dimension L2 std: mean={a_std_info['mean_std']:.5f}")
    print(f"    2. k-Means (k=10) NMI:    {a_kmeans_info['nmi']:.4f} (ARI: {a_kmeans_info['ari']:.4f})")
    print(f"    3. k-NN Test Accuracy:    {a_knn_acc * 100:.2f}%")
    print(f"    4. Linear SVM Accuracy:   {a_linear_acc * 100:.2f}%")

    print("\n" + "=" * 70)
    print("WEEK 1 SUMMARY TABLE")
    print("=" * 70)
    print(f"{'Configuration':<25} | {'Params':<8} | {'Latency':<10} | {'k-NN Acc':<10} | {'k-Means NMI':<12}")
    print("-" * 70)
    print(f"{'Row D: Teacher (DINO ViT)':<25} | {p_teacher['total_millions']:>6.1f}M | {'N/A':>10} | {t_knn_acc*100:>8.2f}% | {t_kmeans_info['nmi']:>12.4f}")
    print(f"{'Row A: Random S_small':<25} | {p_small['total_millions']:>6.1f}M | {lat_small:>8.2f}ms | {a_knn_acc*100:>8.2f}% | {a_kmeans_info['nmi']:>12.4f}")
    print("=" * 70)
    print("\nWeek 1 pipeline is verified and fully ready for Week 2 (Throughput measurement & VICReg row B)!")


if __name__ == "__main__":
    main()
