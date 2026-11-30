#!/usr/bin/env python3
"""MO433 Project - Phase 3 Resumable Training Orchestrator.

Executes all 20 trainings (validating cached config metadata and supporting --force):
1. Ablation (50% Unlabeled Data = 10,800 images — run first):
   - Row B (VICReg) & Row C (Cosine Distillation): S_small (seeds 42, 43, 44) + S_large (seeds 42, 43)
2. Main Comparison (100% Unlabeled Data = 21,600 images):
   - Row B (VICReg) & Row C (Cosine Distillation): S_small (seeds 42, 43, 44) + S_large (seeds 42, 43)

Immediately after each training completes, extracts deterministic train/test features and runs
the mandatory collapse & k-NN / k-Means sanity check.
"""

import argparse
import json
import os
import time
from torch.utils.data import DataLoader

from src.utils import get_device
from src.dataset import prepare_eurosat_data, EvalTensorDataset
from src.models import load_dino_teacher
from src.train import train_direct_vicreg, train_distilled_student
from src.probes import extract_features, check_embedding_std, evaluate_knn, evaluate_kmeans


def run_suite(
    data_tag: str,
    unlabeled_images,
    eval_train_loader,
    eval_test_loader,
    teacher,
    device,
    epochs: int,
    batch_size: int,
    lr: float,
    force: bool = False,
):
    configs = [
        ("small", [42, 43, 44]),
        ("large", [42, 43]),
    ]

    for variant, seeds in configs:
        for row in ["B", "C"]:
            for seed in seeds:
                tag = f"row{row}_{data_tag}_{variant}_seed{seed}"
                ckpt_path = f"./outputs/checkpoints/{tag}.pt"
                log_path = f"./outputs/logs/{tag}.json"
                tr_feat_path = f"./outputs/features/{tag}_train.npz"
                te_feat_path = f"./outputs/features/{tag}_test.npz"
                diag_path = f"./outputs/logs/{tag}_diag.json"

                print(f"\n--- [{tag}] (N={len(unlabeled_images)}, epochs={epochs}, batch={batch_size}) ---", flush=True)
                if row == "B":
                    student, retrained = train_direct_vicreg(
                        variant=variant,
                        seed=seed,
                        unlabeled_images_uint8=unlabeled_images,
                        device=device,
                        epochs=epochs,
                        batch_size=batch_size,
                        lr=lr,
                        ckpt_path=ckpt_path,
                        log_path=log_path,
                        force=force,
                    )
                else:
                    student, retrained = train_distilled_student(
                        variant=variant,
                        seed=seed,
                        unlabeled_images_uint8=unlabeled_images,
                        teacher=teacher,
                        device=device,
                        epochs=epochs,
                        batch_size=batch_size,
                        lr=lr,
                        ckpt_path=ckpt_path,
                        log_path=log_path,
                        force=force,
                    )

                refresh_feats = force or retrained
                tr_f, tr_y = extract_features(student, eval_train_loader, device, cache_path=tr_feat_path, force=refresh_feats)
                te_f, te_y = extract_features(student, eval_test_loader, device, cache_path=te_feat_path, force=refresh_feats)

                if refresh_feats or not os.path.exists(diag_path):
                    std_info = check_embedding_std(te_f)
                    km_info = evaluate_kmeans(te_f, te_y, n_clusters=10)
                    knn_acc = evaluate_knn(tr_f, tr_y, te_f, te_y, num_classes=10)
                    diag = {
                        "tag": tag,
                        "std": std_info,
                        "kmeans": km_info,
                        "knn_100pct_acc": round(knn_acc * 100.0, 2),
                    }
                    with open(diag_path, "w") as f:
                        json.dump(diag, f, indent=2)
                else:
                    with open(diag_path, "r") as f:
                        diag = json.load(f)

                print(
                    f"  -> Collapse check: std={diag['std']['mean_std']:.5f} (collapsed={diag['std']['is_collapsed']}) | "
                    f"k-NN(100%)={diag['knn_100pct_acc']:.2f}% | k-Means NMI={diag['kmeans']['nmi']:.4f}",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description="MO433 Full Training Suite Runner")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs per student training (default: 20)")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Base learning rate for AdamW")
    parser.add_argument("--mode", choices=["all", "ablation50", "main100"], default="all")
    parser.add_argument("--force", action="store_true", help="Force retraining and feature re-extraction")
    args = parser.parse_args()

    device = get_device()
    os.makedirs("./outputs/checkpoints", exist_ok=True)
    os.makedirs("./outputs/features", exist_ok=True)
    os.makedirs("./outputs/logs", exist_ok=True)

    data = prepare_eurosat_data("./data")
    train_images, train_labels = data["train_images"], data["train_labels"]
    test_images, test_labels = data["test_images"], data["test_labels"]
    unlabeled_50_images = train_images[data["unlabeled_50_idx"]]

    eval_train_loader = DataLoader(EvalTensorDataset(train_images, train_labels, 64), batch_size=128, shuffle=False, num_workers=0)
    eval_test_loader = DataLoader(EvalTensorDataset(test_images, test_labels, 64), batch_size=128, shuffle=False, num_workers=0)

    teacher, _ = load_dino_teacher(device=device)

    t0 = time.perf_counter()
    if args.mode in ("all", "ablation50"):
        print("\n" + "=" * 72, flush=True)
        print("PART 1: ABLATION (50% UNLABELED DATA = 10,800 IMAGES)", flush=True)
        print("=" * 72, flush=True)
        run_suite(
            data_tag="data50",
            unlabeled_images=unlabeled_50_images,
            eval_train_loader=eval_train_loader,
            eval_test_loader=eval_test_loader,
            teacher=teacher,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            force=args.force,
        )

    if args.mode in ("all", "main100"):
        print("\n" + "=" * 72, flush=True)
        print("PART 2: MAIN COMPARISON (100% UNLABELED DATA = 21,600 IMAGES)", flush=True)
        print("=" * 72, flush=True)
        run_suite(
            data_tag="data100",
            unlabeled_images=train_images,
            eval_train_loader=eval_train_loader,
            eval_test_loader=eval_test_loader,
            teacher=teacher,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            force=args.force,
        )

    elapsed_min = (time.perf_counter() - t0) / 60.0
    print(f"\nAll requested trainings and feature extractions finished in {elapsed_min:.1f} minutes!", flush=True)


if __name__ == "__main__":
    main()
