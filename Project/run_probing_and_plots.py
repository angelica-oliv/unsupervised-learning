#!/usr/bin/env python3
"""MO433 Project - Phase 4 Complete Probing, Diagnostics & Publication Figures Generator.

Implements Sections 3.6, 3.7, 3.8, 5, and 6:
1. Selects SVM hyperparameters (C_linear, C_rbf, gamma_rbf) ONCE via 5-fold CV strictly inside
   the 100% training split on Row B (S_small, seed=42, data100), then freezes them everywhere.
2. Evaluates all encoders (A, B, C, D) across:
   - Both student sizes (S_small: 3 seeds; S_large: 2 seeds + individual seed runs recorded)
   - Both unlabeled data settings (100% main comparison & 50% mandatory ablation)
   - All 4 label fractions (1%, 10%, 50%, 100%) x 3 independent stratified draws (0, 1, 2)
   - All 3 probes (k-NN cosine, Linear SVM, RBF SVM)
   - Unsupervised diagnostics (per-dim L2 std, k-Means NMI & ARI on test set)
3. Exports structured JSON and CSV tables to ./outputs/results/ and publication-quality Portuguese
   figures (.pdf + .png) directly into ./report/figs/ for the Overleaf report.
"""

import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dataset import load_label_subsets, EUROSAT_CLASSES
from src.probes import (
    preprocess_features,
    tune_svm_hyperparameters,
    evaluate_knn,
    evaluate_linear_svm,
    evaluate_rbf_svm,
    evaluate_kmeans,
    check_embedding_std,
    compute_2d_tsne,
    compute_2d_umap,
)


def load_cached_npz(tag: str):
    tr = np.load(f"./outputs/features/{tag}_train.npz")
    te = np.load(f"./outputs/features/{tag}_test.npz")
    return tr["feats"], tr["labels"], te["feats"], te["labels"]


def probe_single_encoder(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    subsets: dict,
    svm_hparams: dict,
) -> dict:
    """Runs all 3 probes across all 4 fractions and 3 stratified draws, plus k-Means & std."""
    fractions = [0.01, 0.10, 0.50, 1.00]
    res_by_frac = {}

    for frac in fractions:
        draws = [0] if frac == 1.0 else [0, 1, 2]
        knn_draws, lin_draws, rbf_draws = [], [], []
        for d in draws:
            idx = subsets[(frac, d)]
            X_tr_sub = X_train_raw[idx]
            y_tr_sub = y_train[idx]

            knn_acc = evaluate_knn(X_tr_sub, y_tr_sub, X_test_raw, y_test, num_classes=10) * 100.0
            X_tr_sc, X_te_sc = preprocess_features(X_tr_sub, X_test_raw)
            lin_acc = evaluate_linear_svm(X_tr_sc, y_tr_sub, X_te_sc, y_test, C=svm_hparams["linear_C"]) * 100.0
            rbf_acc = evaluate_rbf_svm(
                X_tr_sc, y_tr_sub, X_te_sc, y_test,
                C=svm_hparams["rbf_C"], gamma=svm_hparams["rbf_gamma"], max_train_samples=10000
            ) * 100.0

            knn_draws.append(knn_acc)
            lin_draws.append(lin_acc)
            rbf_draws.append(rbf_acc)

        res_by_frac[str(frac)] = {
            "knn_draws": [round(v, 3) for v in knn_draws],
            "lin_draws": [round(v, 3) for v in lin_draws],
            "rbf_draws": [round(v, 3) for v in rbf_draws],
            "knn_mean": round(float(np.mean(knn_draws)), 2),
            "lin_mean": round(float(np.mean(lin_draws)), 2),
            "rbf_mean": round(float(np.mean(rbf_draws)), 2),
        }

    km = evaluate_kmeans(X_test_raw, y_test, n_clusters=10)
    std_info = check_embedding_std(X_test_raw)
    return {
        "fractions": res_by_frac,
        "kmeans_nmi": round(km["nmi"], 4),
        "kmeans_ari": round(km["ari"], 4),
        "embed_std": round(std_info["mean_std"], 5),
        "is_collapsed": std_info["is_collapsed"],
    }


def aggregate_across_seeds(seed_runs: dict) -> dict:
    """Aggregates across model seeds AND stratified label-subset draws (per Section 2.1, p. 4)."""
    fractions = ["0.01", "0.1", "0.5", "1.0"]
    agg_fracs = {}
    for f_key in fractions:
        all_knn, all_lin, all_rbf = [], [], []
        per_seed_lin = {}
        per_seed_knn = {}
        per_seed_rbf = {}
        for sd, r in seed_runs.items():
            f_data = r["fractions"][f_key]
            all_knn.extend(f_data["knn_draws"])
            all_lin.extend(f_data["lin_draws"])
            all_rbf.extend(f_data["rbf_draws"])
            per_seed_lin[str(sd)] = f_data["lin_mean"]
            per_seed_knn[str(sd)] = f_data["knn_mean"]
            per_seed_rbf[str(sd)] = f_data["rbf_mean"]

        agg_fracs[f_key] = {
            "knn_mean": round(float(np.mean(all_knn)), 2),
            "knn_std": round(float(np.std(all_knn)), 2),
            "lin_mean": round(float(np.mean(all_lin)), 2),
            "lin_std": round(float(np.std(all_lin)), 2),
            "rbf_mean": round(float(np.mean(all_rbf)), 2),
            "rbf_std": round(float(np.std(all_rbf)), 2),
            "per_seed_lin": per_seed_lin,
            "per_seed_knn": per_seed_knn,
            "per_seed_rbf": per_seed_rbf,
        }

    nmis = [r["kmeans_nmi"] for r in seed_runs.values()]
    aris = [r["kmeans_ari"] for r in seed_runs.values()]
    stds = [r["embed_std"] for r in seed_runs.values()]

    return {
        "fractions": agg_fracs,
        "nmi_mean": round(float(np.mean(nmis)), 4),
        "nmi_std": round(float(np.std(nmis)), 4),
        "ari_mean": round(float(np.mean(aris)), 4),
        "ari_std": round(float(np.std(aris)), 4),
        "embed_std_mean": round(float(np.mean(stds)), 5),
        "per_seed_nmi": {str(sd): r["kmeans_nmi"] for sd, r in seed_runs.items()},
    }


def make_plots(summary: dict, fig_dir: str = "./report/figs"):
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })

    fracs = [0.01, 0.10, 0.50, 1.00]
    frac_pct = [1, 10, 50, 100]
    f_keys = ["0.01", "0.1", "0.5", "1.0"]

    colors = {"A": "#7f8c8d", "B": "#d95f02", "C": "#1b9e77", "D": "#386cb0"}

    # ---------------------------------------------------------
    # Figure 1: Label-Efficiency Curves (S_small & S_large side by side)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    for ax, (variant, title_lbl) in zip(axes, [
        ("small", r"Estudante Pequeno ($S_{\mathrm{small}}$, 1,09M parâm.)"),
        ("large", r"Estudante Grande ($S_{\mathrm{large}}$, 4,37M parâm.)"),
    ]):
        # Row D (Teacher)
        d_means = [summary["D"]["fractions"][k]["lin_mean"] for k in f_keys]
        d_stds = [summary["D"]["fractions"][k]["lin_std"] for k in f_keys]
        ax.plot(frac_pct, d_means, "--s", color=colors["D"], lw=2.0, label="Linha D: Professor DINO ViT-S/16 (21,7M)")
        ax.fill_between(frac_pct, np.array(d_means) - np.array(d_stds), np.array(d_means) + np.array(d_stds), color=colors["D"], alpha=0.12)

        # Row C (Distilled)
        c_data = summary["main100"][variant]["C"]
        c_means = [c_data["fractions"][k]["lin_mean"] for k in f_keys]
        c_stds = [c_data["fractions"][k]["lin_std"] for k in f_keys]
        ax.plot(frac_pct, c_means, "-o", color=colors["C"], lw=2.3, label="Linha C: Estudante Destilado (Cosseno)")
        ax.fill_between(frac_pct, np.array(c_means) - np.array(c_stds), np.array(c_means) + np.array(c_stds), color=colors["C"], alpha=0.18)

        # Row B (Direct VICReg)
        b_data = summary["main100"][variant]["B"]
        b_means = [b_data["fractions"][k]["lin_mean"] for k in f_keys]
        b_stds = [b_data["fractions"][k]["lin_std"] for k in f_keys]
        ax.plot(frac_pct, b_means, "-^", color=colors["B"], lw=2.3, label="Linha B: Estudante Direto (VICReg)")
        ax.fill_between(frac_pct, np.array(b_means) - np.array(b_stds), np.array(b_means) + np.array(b_stds), color=colors["B"], alpha=0.18)

        # Row A (Random)
        a_data = summary["A"][variant]
        a_means = [a_data["fractions"][k]["lin_mean"] for k in f_keys]
        a_stds = [a_data["fractions"][k]["lin_std"] for k in f_keys]
        ax.plot(frac_pct, a_means, ":d", color=colors["A"], lw=1.9, label="Linha A: Inicialização Aleatória")
        ax.fill_between(frac_pct, np.array(a_means) - np.array(a_stds), np.array(a_means) + np.array(a_stds), color=colors["A"], alpha=0.15)

        # Show individual seed runs for S_large per Section 2.1 (p. 4)
        if variant == "large":
            for sd in c_data["fractions"]["1.0"]["per_seed_lin"].keys():
                ax.scatter(frac_pct, [c_data["fractions"][k]["per_seed_lin"][sd] for k in f_keys], color=colors["C"], marker="x", s=35, alpha=0.75)
                ax.scatter(frac_pct, [b_data["fractions"][k]["per_seed_lin"][sd] for k in f_keys], color=colors["B"], marker="+", s=45, alpha=0.75)

        ax.set_xscale("log")
        ax.set_xticks(frac_pct)
        ax.set_xticklabels(["1%", "10%", "50%", "100%"])
        ax.set_xlabel("Fração de Rótulos de Treino (escala log)")
        ax.set_title(title_lbl)

    axes[0].set_ylabel("Acurácia na SVM Linear (%)")
    axes[0].legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "curva_eficiencia_rotulos.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "curva_eficiencia_rotulos.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------
    # Figure 2: Gap (C - B) vs Student Parameters & Ablation Interaction
    # ---------------------------------------------------------
    params_m = [
        summary["profiles"]["S_small"]["params"]["total_millions"],
        summary["profiles"]["S_large"]["params"]["total_millions"],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)

    # Left panel: Gap (C - B) across label fractions at 100% unlabeled data
    frac_colors = {"0.01": "#e41a1c", "0.1": "#ff7f00", "0.5": "#377eb8", "1.0": "#4daf4a"}
    frac_names = {"0.01": "1% rótulos", "0.1": "10% rótulos", "0.5": "50% rótulos", "1.0": "100% rótulos"}
    for fk in f_keys:
        gaps, errs = [], []
        for v in ["small", "large"]:
            cm = summary["main100"][v]["C"]["fractions"][fk]["lin_mean"]
            cs = summary["main100"][v]["C"]["fractions"][fk]["lin_std"]
            bm = summary["main100"][v]["B"]["fractions"][fk]["lin_mean"]
            bs = summary["main100"][v]["B"]["fractions"][fk]["lin_std"]
            gaps.append(cm - bm)
            errs.append(float(np.sqrt(cs ** 2 + bs ** 2)))
        axes[0].errorbar(params_m, gaps, yerr=errs, marker="o", lw=2.0, capsize=4, color=frac_colors[fk], label=frac_names[fk])
    axes[0].axhline(0.0, color="black", ls="--", lw=1.1, alpha=0.7)
    axes[0].set_xticks(params_m)
    axes[0].set_xticklabels([f"$S_{{\\mathrm{{small}}}}$\n({params_m[0]:.2f}M)", f"$S_{{\\mathrm{{large}}}}$\n({params_m[1]:.2f}M)"])
    axes[0].set_xlabel("Tamanho do Estudante (Parâmetros)")
    axes[0].set_ylabel("Ganho da Destilação $(C - B)$ em p.p. (SVM Linear)")
    axes[0].set_title("Ganho $(C - B)$ vs. Capacidade (100% Dados Não Rotulados)")
    axes[0].legend(loc="best", frameon=True)

    # Right panel: Ablation interaction (50% vs 100% unlabeled data) at 10% and 100% labels
    for dtag, ls_style, dlabel in [("data50", "--", "50% Não Rotulados (10,8k)"), ("main100", "-", "100% Não Rotulados (21,6k)")]:
        for fk, mkr, col in [("0.1", "s", "#7570b3"), ("1.0", "o", "#1b9e77")]:
            src = summary["ablation50"] if dtag == "data50" else summary["main100"]
            gaps, errs = [], []
            for v in ["small", "large"]:
                cm = src[v]["C"]["fractions"][fk]["lin_mean"]
                cs = src[v]["C"]["fractions"][fk]["lin_std"]
                bm = src[v]["B"]["fractions"][fk]["lin_mean"]
                bs = src[v]["B"]["fractions"][fk]["lin_std"]
                gaps.append(cm - bm)
                errs.append(float(np.sqrt(cs ** 2 + bs ** 2)))
            axes[1].errorbar(
                params_m, gaps, yerr=errs, linestyle=ls_style, marker=mkr, lw=2.0, capsize=4, color=col,
                label=f"{dlabel} — {frac_names[fk]}"
            )
    axes[1].axhline(0.0, color="black", ls="--", lw=1.1, alpha=0.7)
    axes[1].set_xticks(params_m)
    axes[1].set_xticklabels([f"$S_{{\\mathrm{{small}}}}$\n({params_m[0]:.2f}M)", f"$S_{{\\mathrm{{large}}}}$\n({params_m[1]:.2f}M)"])
    axes[1].set_xlabel("Tamanho do Estudante (Parâmetros)")
    axes[1].set_title("Ablação: Volume Não Rotulado × Tamanho do Estudante")
    axes[1].legend(loc="best", frameon=True, fontsize=8.2)

    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "ganho_c_vs_b_parametros.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "ganho_c_vs_b_parametros.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------
    # Figure 3: 4-Panel 2D t-SNE Projection (Rows A, B, C, D)
    # ---------------------------------------------------------
    print("Computing 4-panel 2D t-SNE projections on identical test subset...", flush=True)
    _, _, te_A, y_te = load_cached_npz("rowA_small_seed42")
    _, _, te_B, _ = load_cached_npz("rowB_data100_small_seed42")
    _, _, te_C, _ = load_cached_npz("rowC_data100_small_seed42")
    _, _, te_D, _ = load_cached_npz("rowD_teacher")

    rng = np.random.RandomState(42)
    vis_idx = rng.choice(len(y_te), size=2000, replace=False)
    vis_y = y_te[vis_idx]

    panels = [
        ("Linha A: Aleatório ($S_{\\mathrm{small}}$)", te_A, summary["A"]["small"]["nmi_mean"], summary["A"]["small"]["fractions"]["1.0"]["lin_mean"]),
        ("Linha B: Direto VICReg ($S_{\\mathrm{small}}$)", te_B, summary["main100"]["small"]["B"]["nmi_mean"], summary["main100"]["small"]["B"]["fractions"]["1.0"]["lin_mean"]),
        ("Linha C: Destilado ViT$\\to$CNN ($S_{\\mathrm{small}}$)", te_C, summary["main100"]["small"]["C"]["nmi_mean"], summary["main100"]["small"]["C"]["fractions"]["1.0"]["lin_mean"]),
        ("Linha D: Professor DINO ViT-S/16", te_D, summary["D"]["nmi_mean"], summary["D"]["fractions"]["1.0"]["lin_mean"]),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.3))
    cmap = plt.get_cmap("tab10")
    for ax, (ptitle, emb, nmi_val, lin_val) in zip(axes, panels):
        proj = compute_2d_tsne(emb, indices=vis_idx, random_state=42)
        sc = ax.scatter(proj[:, 0], proj[:, 1], c=vis_y, cmap=cmap, s=9, alpha=0.78, vmin=0, vmax=9)
        ax.set_title(f"{ptitle}\nSVM Lin: {lin_val:.1f}% | NMI: {nmi_val:.3f}", fontsize=10.0)
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap(i), markersize=7, label=EUROSAT_CLASSES[i]) for i in range(10)]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.10), frameon=True, fontsize=8.8)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "painel_tsne_4linhas.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "painel_tsne_4linhas.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------
    # Figure 4: Training Curves & Compute Cost (GPU-Minutes vs Accuracy)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    for row_id, col, lbl_pref in [("B", colors["B"], "Linha B (VICReg)"), ("C", colors["C"], "Linha C (Destilação)")]:
        for var, ls in [("small", "-"), ("large", "--")]:
            with open(f"./outputs/logs/row{row_id}_data100_{var}_seed42.json") as f:
                lg = json.load(f)
            eps = [h["epoch"] for h in lg["history"]]
            lss = [h["loss"] for h in lg["history"]]
            # Normalize loss to [0, 1] relative to epoch 1 so VICReg (~20) and Cosine (~0.4) share clean axis
            lss_norm = np.array(lss) / (lss[0] + 1e-12)
            axes[0].plot(eps, lss_norm, linestyle=ls, color=col, lw=2.0, label=f"{lbl_pref} — $S_{{\\mathrm{{{var}}}}}$")
    axes[0].set_xlabel("Época de Treinamento")
    axes[0].set_ylabel("Perda Relativa ($\\mathcal{L}_t / \\mathcal{L}_1$)")
    axes[0].set_title("Convergência do Treinamento (100% Não Rotulados)")
    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)

    # Right panel: Accuracy vs Local Training Time (minutes per run)
    pts = [
        ("A ($S_{\\mathrm{small}}$)", 0.0, summary["A"]["small"]["fractions"]["1.0"]["lin_mean"], colors["A"], "d", (7, -3)),
        ("A ($S_{\\mathrm{large}}$)", 0.0, summary["A"]["large"]["fractions"]["1.0"]["lin_mean"], colors["A"], "D", (7, -3)),
        ("B ($S_{\\mathrm{small}}$)", summary["timing"]["main100"]["small"]["B_min"], summary["main100"]["small"]["B"]["fractions"]["1.0"]["lin_mean"], colors["B"], "^", (7, 4)),
        ("B ($S_{\\mathrm{large}}$)", summary["timing"]["main100"]["large"]["B_min"], summary["main100"]["large"]["B"]["fractions"]["1.0"]["lin_mean"], colors["B"], "v", (-58, -14)),
        ("C ($S_{\\mathrm{small}}$)", summary["timing"]["main100"]["small"]["C_min"], summary["main100"]["small"]["C"]["fractions"]["1.0"]["lin_mean"], colors["C"], "o", (-24, -16)),
        ("C ($S_{\\mathrm{large}}$)", summary["timing"]["main100"]["large"]["C_min"], summary["main100"]["large"]["C"]["fractions"]["1.0"]["lin_mean"], colors["C"], "s", (-58, -16)),
    ]
    for name, t_min, acc_v, col, mk, offset in pts:
        axes[1].scatter([t_min], [acc_v], color=col, marker=mk, s=90, zorder=4)
        axes[1].annotate(name, (t_min, acc_v), textcoords="offset points", xytext=offset, fontsize=8.8)
    axes[1].axhline(summary["D"]["fractions"]["1.0"]["lin_mean"], color=colors["D"], ls="--", lw=1.6, label="Teto Linha D (Professor ViT-S/16: 96,8%)")
    axes[1].set_xlim(-3, 53)
    axes[1].set_ylim(62, 99.2)
    axes[1].set_xlabel("Tempo Local de Treino por Execução no Apple M3 Pro (min)")
    axes[1].set_ylabel("Acurácia SVM Linear a 100% Rótulos (%)")
    axes[1].set_title("Custo Computacional Local vs. Qualidade da Representação")
    axes[1].legend(loc="lower right", frameon=True)

    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "convergencia_e_custo.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "convergencia_e_custo.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs("./outputs/results", exist_ok=True)
    subsets = load_label_subsets("./data/label_subsets.pkl")

    with open("./outputs/logs/week1_2_summary.json", "r") as f:
        w12 = json.load(f)

    # 1. Tune SVM Hyperparameters ONCE on Row B (S_small, seed=42, 100% labels)
    print("[Step 1/4] Selecting & freezing SVM hyperparameters via 5-fold CV on Row B (S_small, seed=42)...", flush=True)
    b_tr_f, b_tr_y, _, _ = load_cached_npz("rowB_data100_small_seed42")
    svm_hparams = tune_svm_hyperparameters(b_tr_f, b_tr_y, save_path="./outputs/results/frozen_svm_hparams.json")
    print(f"  • Frozen SVM hyperparameters: {svm_hparams}", flush=True)

    # 2. Probe Row D (Teacher)
    print("\n[Step 2/4] Probing Row D (Teacher) and Row A (Random Baselines)...", flush=True)
    d_tr_f, d_tr_y, d_te_f, d_te_y = load_cached_npz("rowD_teacher")
    d_single = probe_single_encoder(d_tr_f, d_tr_y, d_te_f, d_te_y, subsets, svm_hparams)
    d_agg = aggregate_across_seeds({42: d_single})

    # Probe Row A across seeds
    a_agg = {}
    for variant, seeds in [("small", [42, 43, 44]), ("large", [42, 43])]:
        s_runs = {}
        for sd in seeds:
            tr_f, tr_y, te_f, te_y = load_cached_npz(f"rowA_{variant}_seed{sd}")
            s_runs[sd] = probe_single_encoder(tr_f, tr_y, te_f, te_y, subsets, svm_hparams)
        a_agg[variant] = aggregate_across_seeds(s_runs)

    # 3. Probe Main Comparison (data100) and Mandatory Ablation (data50)
    print("\n[Step 3/4] Probing all 20 trained student models (Main 100% + Ablation 50%)...", flush=True)
    exp_agg = {"main100": {}, "ablation50": {}}
    timing = {"main100": {}, "ablation50": {}}

    for exp_key, dtag in [("main100", "data100"), ("ablation50", "data50")]:
        for variant, seeds in [("small", [42, 43, 44]), ("large", [42, 43])]:
            exp_agg[exp_key][variant] = {}
            timing[exp_key][variant] = {}
            for row in ["B", "C"]:
                s_runs = {}
                mins = []
                t_mins = []
                for sd in seeds:
                    tag = f"row{row}_{dtag}_{variant}_seed{sd}"
                    print(f"  • Probing {tag}...", flush=True)
                    tr_f, tr_y, te_f, te_y = load_cached_npz(tag)
                    s_runs[sd] = probe_single_encoder(tr_f, tr_y, te_f, te_y, subsets, svm_hparams)
                    with open(f"./outputs/logs/{tag}.json", "r") as lf:
                        lg = json.load(lf)
                    mins.append(lg["total_seconds"] / 60.0)
                    if row == "C":
                        t_mins.append(lg.get("teacher_forward_seconds", 0.0) / 60.0)
                exp_agg[exp_key][variant][row] = aggregate_across_seeds(s_runs)
                timing[exp_key][variant][f"{row}_min"] = round(float(np.mean(mins)), 2)
                if row == "C":
                    timing[exp_key][variant]["C_teacher_min"] = round(float(np.mean(t_mins)), 2)

    full_summary = {
        "svm_frozen_hparams": svm_hparams,
        "profiles": w12["architecture_profiles"],
        "throughput_week2": w12["throughput_week2"],
        "A": a_agg,
        "D": d_agg,
        "main100": exp_agg["main100"],
        "ablation50": exp_agg["ablation50"],
        "timing": timing,
    }

    with open("./outputs/results/full_summary.json", "w") as f:
        json.dump(full_summary, f, indent=2)

    # Export flat CSV table per Section 3.8
    csv_path = "./outputs/results/main_results_table.csv"
    with open(csv_path, "w", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow([
            "Row", "StudentSize", "Params_M", "FLOPs_M", "Latency_B64_ms",
            "LabelFraction", "kNN_Mean", "kNN_Std", "LinearSVM_Mean", "LinearSVM_Std",
            "RBFSVM_Mean", "RBFSVM_Std", "kMeans_NMI", "kMeans_ARI"
        ])
        rows_to_write = []
        for variant, p_key in [("small", "S_small"), ("large", "S_large")]:
            pf = w12["architecture_profiles"][p_key]
            rows_to_write.append((f"A (Random {variant})", variant, pf, a_agg[variant]))
            rows_to_write.append((f"B (VICReg {variant})", variant, pf, exp_agg["main100"][variant]["B"]))
            rows_to_write.append((f"C (Distilled {variant})", variant, pf, exp_agg["main100"][variant]["C"]))
        pf_d = w12["architecture_profiles"]["Teacher_DINO_ViTS16"]
        rows_to_write.append(("D (Teacher DINO ViT-S/16)", "teacher", pf_d, d_agg))

        for rname, var, pf, agg in rows_to_write:
            for fk in ["0.01", "0.1", "0.5", "1.0"]:
                fd = agg["fractions"][fk]
                writer.writerow([
                    rname, var, pf["params"]["total_millions"], pf["flops"]["mflops_per_image"],
                    pf["latency_b64"]["batch_ms"], fk,
                    fd["knn_mean"], fd["knn_std"], fd["lin_mean"], fd["lin_std"],
                    fd["rbf_mean"], fd["rbf_std"], agg["nmi_mean"], agg["ari_mean"],
                ])

    # 4. Generate Publication Plots
    print("\n[Step 4/4] Generating publication figures in ./report/figs/...", flush=True)
    make_plots(full_summary, fig_dir="./report/figs")
    print("All probing tables and figures successfully generated!", flush=True)


if __name__ == "__main__":
    main()
