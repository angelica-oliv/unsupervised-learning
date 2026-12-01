#!/usr/bin/env python3
"""MO433 Project - Stage 1 (run_data_and_baselines.py): data, profiling, Rows A & D baselines and throughput:
1. Downloads EuroSAT (27,000 64x64 RGB images) and creates deterministic splits & stratified subsets:
   - data/eurosat_splits.pkl (21,600 train / 5,400 held-out test)
   - data/label_subsets.pkl (1%, 10%, 50%, 100% x 3 draws)
   - data/unlabeled_50pct.pkl (10,800 images for ablation)
2. Profiles Student Family (S_small & S_large) and Frozen Teacher (DINO ViT-S/16):
   - Parameter counts, FLOPs per image, and inference latency (ms).
3. Executes Frozen Teacher Sanity Check (Row D) and caches Row D features.
4. Evaluates Random Init Baselines (Row A, BatchNorm strictly in eval() mode) across ALL required seeds:
   - S_small: seeds 42, 43, 44
   - S_large: seeds 42, 43
   and caches Row A features.
5. Executes Throughput Benchmark:
   - (i) CPU DataLoader + augmentation img/s vs GPUSSLTransform img/s
   - (ii) Row B (VICReg) training step img/s for S_small and S_large
   - (iii) Teacher forward pass at 224x224 (fp16) img/s
"""

import argparse
import json
import os
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.utils import (
    get_device,
    get_hardware_label,
    sync_device,
    set_seed,
    count_parameters,
    compute_flops,
    measure_latency,
)
from src.dataset import (
    prepare_eurosat_data,
    EvalTensorDataset,
    UnlabeledTwoViewDataset,
    RawUnlabeledDataset,
    GPUSSLTransform,
)
from src.models import (
    build_student_small,
    build_student_large,
    load_dino_teacher,
    VICRegProjector,
)
from src.probes import (
    extract_features,
    check_embedding_std,
    evaluate_knn,
    evaluate_kmeans,
)
from lightly.loss import VICRegLoss


def benchmark_throughput(train_images: torch.Tensor, teacher, device: torch.device, batch_size: int = 128) -> dict:
    """Measures throughput (img/s) of every pipeline component with CUDA & MPS synchronization."""
    print("\n[Step 5/5] Running Throughput Benchmark...", flush=True)

    # (i-a) CPU DataLoader with 2-view augmentation (spawn avoids Linux fork deadlocks after OpenMP)
    cpu_ds = UnlabeledTwoViewDataset(train_images[:2560], img_size=64)
    cpu_loader = DataLoader(cpu_ds, batch_size=batch_size, shuffle=True, num_workers=2, multiprocessing_context="spawn")
    t0 = time.perf_counter()
    n_imgs = 0
    for v1, v2 in cpu_loader:
        n_imgs += v1.size(0)
    dt_cpu = time.perf_counter() - t0
    cpu_aug_ips = n_imgs / dt_cpu

    # (i-b) Raw DataLoader + GPUSSLTransform (2 views on CUDA/MPS)
    raw_ds = RawUnlabeledDataset(train_images[:5120])
    raw_loader = DataLoader(raw_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    gpu_aug = GPUSSLTransform(img_size=64).to(device)
    for raw_b in raw_loader:
        _ = gpu_aug(raw_b.to(device))
        break
    sync_device(device)
    t0 = time.perf_counter()
    n_imgs = 0
    for raw_b in raw_loader:
        raw_b = raw_b.to(device)
        _ = gpu_aug(raw_b)
        _ = gpu_aug(raw_b)
        n_imgs += raw_b.size(0)
    sync_device(device)
    dt_gpu_aug = time.perf_counter() - t0
    gpu_aug_ips = n_imgs / dt_gpu_aug

    # (ii) Row B (VICReg) step throughput for S_small and S_large
    criterion = VICRegLoss()
    step_ips = {}
    for name, builder in [("S_small", build_student_small), ("S_large", build_student_large)]:
        st = builder().to(device).train()
        pr = VICRegProjector(st.feat_dim, 2048).to(device).train()
        opt = torch.optim.AdamW(list(st.parameters()) + list(pr.parameters()), lr=1e-3)
        raw_b = train_images[:batch_size].to(device)
        for _ in range(5):
            loss = criterion(pr(st(gpu_aug(raw_b))), pr(st(gpu_aug(raw_b))))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sync_device(device)
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            loss = criterion(pr(st(gpu_aug(raw_b))), pr(st(gpu_aug(raw_b))))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sync_device(device)
        dt = time.perf_counter() - t0
        step_ips[name] = round((iters * batch_size) / dt, 1)

    # (iii) Teacher forward pass at 224x224 (fp16)
    raw_b = train_images[:batch_size].to(device)
    view_b = gpu_aug(raw_b)
    for _ in range(4):
        _ = teacher(view_b, use_fp16=True)
    sync_device(device)
    t0 = time.perf_counter()
    iters = 15
    for _ in range(iters):
        _ = teacher(view_b, use_fp16=True)
    sync_device(device)
    dt_t = time.perf_counter() - t0
    teacher_ips = round((iters * batch_size) / dt_t, 1)

    res = {
        "batch_size": batch_size,
        "cpu_dataloader_2view_img_per_sec": round(cpu_aug_ips, 1),
        "gpu_ssl_transform_2view_img_per_sec": round(gpu_aug_ips, 1),
        "rowB_step_S_small_img_per_sec": step_ips["S_small"],
        "rowB_step_S_large_img_per_sec": step_ips["S_large"],
        "teacher_224px_fp16_img_per_sec": teacher_ips,
    }
    for k, v in res.items():
        print(f"    • {k}: {v}", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser(description="MO433 Phase 1 & 2 Runner")
    parser.add_argument("--force", action="store_true", help="Force re-extraction of cached Row A and Row D features")
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    hw_label = get_hardware_label(device)
    os.makedirs("./outputs/features", exist_ok=True)
    os.makedirs("./outputs/logs", exist_ok=True)

    print("=" * 72, flush=True)
    print("MO433 - PHASE 1 & 2: DATA, PROFILING, SANITY CHECKS & THROUGHPUT", flush=True)
    print(f"Device: {device} ({hw_label})", flush=True)
    print("=" * 72, flush=True)

    # 1. Dataset & Splits
    print("\n[Step 1/5] Preparing EuroSAT (64x64) and persistent splits...", flush=True)
    data = prepare_eurosat_data("./data")
    train_images, train_labels = data["train_images"], data["train_labels"]
    test_images, test_labels = data["test_images"], data["test_labels"]
    print(f"  • Train split: {len(train_labels)} images | Held-out Test split: {len(test_labels)} images", flush=True)
    print(f"  • Stratified label subsets: {len(data['label_subsets'])} configs | 50% Ablation split: {len(data['unlabeled_50_idx'])} images", flush=True)

    eval_train_loader = DataLoader(EvalTensorDataset(train_images, train_labels, 64), batch_size=128, shuffle=False, num_workers=0)
    eval_test_loader = DataLoader(EvalTensorDataset(test_images, test_labels, 64), batch_size=128, shuffle=False, num_workers=0)

    # 2. Architecture Profiling (Params, FLOPs, Latency)
    print("\n[Step 2/5] Profiling Student Family & Frozen Teacher...", flush=True)
    s_small = build_student_small()
    s_large = build_student_large()
    teacher, t_dim = load_dino_teacher(device=None)

    prof = {}
    for name, model, inp_res, fp16 in [
        ("S_small", s_small, 64, False),
        ("S_large", s_large, 64, False),
        ("Teacher_DINO_ViTS16", teacher.backbone, 224, True),
    ]:
        p_info = count_parameters(model)
        f_info = compute_flops(model, input_size=(1, 3, inp_res, inp_res))
        l_info = measure_latency(model, input_size=(64, 3, inp_res, inp_res), device=device, use_fp16=fp16)
        prof[name] = {
            "params": p_info,
            "flops": f_info,
            "latency_b64": l_info,
            "input_resolution": inp_res,
            "feat_dim": getattr(model, "feat_dim", getattr(model, "num_features", 384)),
        }
        print(
            f"  • {name:<20} | Params: {p_info['total_millions']:>6.2f}M | "
            f"FLOPs/img: {f_info['mflops_per_image']:>7.1f}M | "
            f"Latency (B=64): {l_info['batch_ms']:>6.2f} ms ({l_info['per_image_ms']:.3f} ms/img)",
            flush=True,
        )

    # 3. Teacher Sanity Check (Row D)
    print("\n[Step 3/5] Running Frozen Teacher Sanity Check (Row D: DINO ViT-S/16)...", flush=True)
    teacher = teacher.to(device).eval()
    t_tr_feats, t_tr_lbls = extract_features(teacher, eval_train_loader, device, cache_path="./outputs/features/rowD_teacher_train.npz", force=args.force)
    t_te_feats, t_te_lbls = extract_features(teacher, eval_test_loader, device, cache_path="./outputs/features/rowD_teacher_test.npz", force=args.force)

    t_std = check_embedding_std(t_te_feats)
    t_km = evaluate_kmeans(t_te_feats, t_te_lbls, n_clusters=10)
    t_knn = evaluate_knn(t_tr_feats, t_tr_lbls, t_te_feats, t_te_lbls, num_classes=10)
    print(f"  • Embedding L2 std: mean={t_std['mean_std']:.5f} (collapsed={t_std['is_collapsed']})", flush=True)
    print(f"  • k-Means (k=10):   NMI={t_km['nmi']:.4f} | ARI={t_km['ari']:.4f}", flush=True)
    print(f"  • k-NN (100%):      Acc={t_knn*100:.2f}%", flush=True)
    assert not t_std["is_collapsed"] and t_km["nmi"] > 0.2 and t_knn > 0.70, "Teacher sanity check failed!"
    print("  [PASSED] Teacher Sanity Check passed all criteria!", flush=True)

    # 4. Random Student Baselines (Row A: 3 seeds for S_small, 2 seeds for S_large)
    print("\n[Step 4/5] Extracting Row A (Random Init, BatchNorm in eval()) across seeds...", flush=True)
    row_a_summary = {}
    for variant, seeds, builder in [
        ("small", [42, 43, 44], build_student_small),
        ("large", [42, 43], build_student_large),
    ]:
        accs = []
        nmis = []
        for sd in seeds:
            set_seed(sd)
            rand_model = builder().to(device)
            rand_model.eval()
            tr_f, tr_y = extract_features(
                rand_model, eval_train_loader, device,
                cache_path=f"./outputs/features/rowA_{variant}_seed{sd}_train.npz",
                force=args.force,
            )
            te_f, te_y = extract_features(
                rand_model, eval_test_loader, device,
                cache_path=f"./outputs/features/rowA_{variant}_seed{sd}_test.npz",
                force=args.force,
            )
            knn_acc = evaluate_knn(tr_f, tr_y, te_f, te_y, num_classes=10)
            km = evaluate_kmeans(te_f, te_y, n_clusters=10)
            accs.append(knn_acc * 100.0)
            nmis.append(km["nmi"])
            print(f"  • Row A ({variant}, seed={sd}): k-NN Acc = {knn_acc*100:.2f}% | k-Means NMI = {km['nmi']:.4f}", flush=True)
        row_a_summary[variant] = {
            "seeds": seeds,
            "knn_mean": round(float(np.mean(accs)), 2),
            "knn_std": round(float(np.std(accs, ddof=1)), 2) if len(accs) > 1 else 0.0,
            "nmi_mean": round(float(np.mean(nmis)), 4),
        }

    # 5. Throughput Benchmark
    tp = benchmark_throughput(train_images, teacher, device, batch_size=128)

    summary = {
        "dataset": "EuroSAT (64x64 RGB, 10 classes)",
        "hardware": hw_label,
        "device_type": device.type,
        "splits": {"train": int(len(train_labels)), "test": int(len(test_labels)), "ablation_50pct": int(len(data["unlabeled_50_idx"]))},
        "architecture_profiles": prof,
        "teacher_sanity_check": {"std": t_std, "kmeans": t_km, "knn_100pct_acc": round(t_knn * 100.0, 2)},
        "rowA_random_baseline": row_a_summary,
        "throughput_week2": tp,
    }
    with open("./outputs/logs/week1_2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved complete Phase 1 & 2 metrics to ./outputs/logs/week1_2_summary.json!", flush=True)


if __name__ == "__main__":
    main()
