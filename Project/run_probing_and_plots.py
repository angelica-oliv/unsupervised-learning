#!/usr/bin/env python3
"""MO433 Project - Phase 4 Complete Probing, Diagnostics & Data-Driven Publication Figures.

Implements Sections 3.6, 3.7, 3.8, 5, and 6:
1. Selects SVM hyperparameters (C_linear, C_rbf, gamma_rbf) ONCE via 5-fold CV strictly inside
   the 100% training split on Row B (S_small, seed=42, data100), then freezes them everywhere.
2. Evaluates all encoders (A, B, C, D) in parallel across:
   - Both student sizes (S_small: 3 seeds; S_large: 2 seeds + individual seed runs recorded)
   - Both unlabeled data settings (100% main comparison & 50% ablation)
   - All 4 label fractions (1%, 10%, 50%, 100%) x 3 independent stratified draws (0, 1, 2)
   - All 3 probes (k-NN cosine with per-class min k, Linear SVM tracking convergence, RBF SVM)
   - Unsupervised diagnostics (per-dim L2 std, k-Means NMI & ARI on test set)
3. Uses sample standard deviation (ddof=1) when pooling >1 runs, exports main_results_table.csv
   (including FeatDim) and ablation_results_table.csv, and generates 100% data-driven figures.
"""

import argparse
import csv
import json
import os
import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import get_device, get_hardware_label
from src.dataset import load_label_subsets, EUROSAT_CLASSES
from src.probes import (
    preprocess_features,
    tune_svm_hyperparameters,
    evaluate_knn,
    evaluate_linear_svm_with_status,
    evaluate_rbf_svm,
    evaluate_kmeans,
    check_embedding_std,
    compute_2d_tsne,
)


def sample_std(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return 0.0
    return float(np.std(arr, ddof=1))


def fmt_pt(val: float, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def load_cached_npz(tag: str):
    tr = np.load(f"./outputs/features/{tag}_train.npz")
    te = np.load(f"./outputs/features/{tag}_test.npz")
    return tr["feats"], tr["labels"], te["feats"], te["labels"]


def probe_single_tag(tag: str, subsets: dict, svm_hparams: dict) -> tuple:
    with threadpool_limits(limits=1):
        X_train_raw, y_train, X_test_raw, y_test = load_cached_npz(tag)
        fractions = [0.01, 0.10, 0.50, 1.00]
        res_by_frac = {}
        non_converged = 0

        for frac in fractions:
            draws = [0] if frac == 1.0 else [0, 1, 2]
            knn_draws, lin_draws, rbf_draws = [], [], []
            for d in draws:
                idx = subsets[(frac, d)]
                X_tr_sub = X_train_raw[idx]
                y_tr_sub = y_train[idx]

                knn_acc = evaluate_knn(X_tr_sub, y_tr_sub, X_test_raw, y_test, num_classes=10) * 100.0
                X_tr_sc, X_te_sc = preprocess_features(X_tr_sub, X_test_raw)
                lin_acc_raw, converged = evaluate_linear_svm_with_status(
                    X_tr_sc, y_tr_sub, X_te_sc, y_test, C=svm_hparams["linear_C"]
                )
                if not converged:
                    non_converged += 1
                lin_acc = lin_acc_raw * 100.0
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
        return tag, {
            "fractions": res_by_frac,
            "kmeans_nmi": round(km["nmi"], 4),
            "kmeans_ari": round(km["ari"], 4),
            "embed_std": round(std_info["mean_std"], 5),
            "is_collapsed": std_info["is_collapsed"],
            "non_converged_linear_svm_fits": non_converged,
        }


def aggregate_across_seeds(seed_runs: dict) -> dict:
    """Aggregates across model seeds AND stratified label-subset draws using sample std (ddof=1)."""
    fractions = ["0.01", "0.1", "0.5", "1.0"]
    agg_fracs = {}
    for f_key in fractions:
        all_knn, all_lin, all_rbf = [], [], []
        per_seed_lin, per_seed_knn, per_seed_rbf = {}, {}, {}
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
            "knn_std": round(sample_std(all_knn), 2),
            "lin_mean": round(float(np.mean(all_lin)), 2),
            "lin_std": round(sample_std(all_lin), 2),
            "rbf_mean": round(float(np.mean(all_rbf)), 2),
            "rbf_std": round(sample_std(all_rbf), 2),
            "per_seed_lin": per_seed_lin,
            "per_seed_knn": per_seed_knn,
            "per_seed_rbf": per_seed_rbf,
        }

    nmis = [r["kmeans_nmi"] for r in seed_runs.values()]
    aris = [r["kmeans_ari"] for r in seed_runs.values()]
    stds = [r["embed_std"] for r in seed_runs.values()]
    non_conv = sum(r.get("non_converged_linear_svm_fits", 0) for r in seed_runs.values())

    return {
        "fractions": agg_fracs,
        "nmi_mean": round(float(np.mean(nmis)), 4),
        "nmi_std": round(sample_std(nmis), 4),
        "ari_mean": round(float(np.mean(aris)), 4),
        "ari_std": round(sample_std(aris), 4),
        "embed_std_mean": round(float(np.mean(stds)), 5),
        "per_seed_nmi": {str(sd): r["kmeans_nmi"] for sd, r in seed_runs.items()},
        "non_converged_linear_svm_fits": int(non_conv),
    }


def make_plots(summary: dict, fig_dir: str = "./report/figs"):
    """Generates all 4 report figures dynamically from summary & training logs (no hard-coded metrics)."""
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

    frac_pct = [1, 10, 50, 100]
    f_keys = ["0.01", "0.1", "0.5", "1.0"]
    colors = {"A": "#7f8c8d", "B": "#d95f02", "C": "#1b9e77", "D": "#386cb0"}

    p_small_m = summary["profiles"]["S_small"]["params"]["total_millions"]
    p_large_m = summary["profiles"]["S_large"]["params"]["total_millions"]
    p_teach_m = summary["profiles"]["Teacher_DINO_ViTS16"]["params"]["total_millions"]
    hw_label = summary.get("hardware", "GPU")

    # ---------------------------------------------------------
    # Figure 1: Label-Efficiency Curves (S_small & S_large)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    for ax, (variant, p_val, title_prefix) in zip(axes, [
        ("small", p_small_m, r"Estudante Pequeno ($S_{\mathrm{small}}$"),
        ("large", p_large_m, r"Estudante Grande ($S_{\mathrm{large}}$"),
    ]):
        d_means = [summary["D"]["fractions"][k]["lin_mean"] for k in f_keys]
        d_stds = [summary["D"]["fractions"][k]["lin_std"] for k in f_keys]
        ax.plot(
            frac_pct, d_means, "--s", color=colors["D"], lw=2.0,
            label=f"Linha D: Professor DINO ViT-S/16 ({fmt_pt(p_teach_m, 1)}M)",
        )
        ax.fill_between(frac_pct, np.array(d_means) - np.array(d_stds), np.array(d_means) + np.array(d_stds), color=colors["D"], alpha=0.12)

        c_data = summary["main100"][variant]["C"]
        c_means = [c_data["fractions"][k]["lin_mean"] for k in f_keys]
        c_stds = [c_data["fractions"][k]["lin_std"] for k in f_keys]
        ax.plot(frac_pct, c_means, "-o", color=colors["C"], lw=2.3, label="Linha C: Estudante Destilado (Cosseno)")
        ax.fill_between(frac_pct, np.array(c_means) - np.array(c_stds), np.array(c_means) + np.array(c_stds), color=colors["C"], alpha=0.18)

        b_data = summary["main100"][variant]["B"]
        b_means = [b_data["fractions"][k]["lin_mean"] for k in f_keys]
        b_stds = [b_data["fractions"][k]["lin_std"] for k in f_keys]
        ax.plot(frac_pct, b_means, "-^", color=colors["B"], lw=2.3, label="Linha B: Estudante Direto (VICReg)")
        ax.fill_between(frac_pct, np.array(b_means) - np.array(b_stds), np.array(b_means) + np.array(b_stds), color=colors["B"], alpha=0.18)

        a_data = summary["A"][variant]
        a_means = [a_data["fractions"][k]["lin_mean"] for k in f_keys]
        a_stds = [a_data["fractions"][k]["lin_std"] for k in f_keys]
        ax.plot(frac_pct, a_means, ":d", color=colors["A"], lw=1.9, label="Linha A: Inicialização Aleatória")
        ax.fill_between(frac_pct, np.array(a_means) - np.array(a_stds), np.array(a_means) + np.array(a_stds), color=colors["A"], alpha=0.15)

        if variant == "large":
            for sd in c_data["fractions"]["1.0"]["per_seed_lin"].keys():
                ax.scatter(frac_pct, [c_data["fractions"][k]["per_seed_lin"][sd] for k in f_keys], color=colors["C"], marker="x", s=35, alpha=0.75)
                ax.scatter(frac_pct, [b_data["fractions"][k]["per_seed_lin"][sd] for k in f_keys], color=colors["B"], marker="+", s=45, alpha=0.75)

        ax.set_xscale("log")
        ax.set_xticks(frac_pct)
        ax.set_xticklabels(["1%", "10%", "50%", "100%"])
        ax.set_xlabel("Fração de Rótulos de Treino (escala log)")
        ax.set_title(f"{title_prefix}, {fmt_pt(p_val, 2)}M parâm.)")

    axes[0].set_ylabel("Acurácia na SVM Linear (%)")
    axes[0].legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "curva_eficiencia_rotulos.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "curva_eficiencia_rotulos.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------
    # Figure 2: Gap (C - B) vs Student Parameters & Ablation Interaction
    # ---------------------------------------------------------
    params_m = [p_small_m, p_large_m]
    n_tr_100 = summary["splits"]["train"]
    n_tr_50 = summary["splits"]["ablation_50pct"]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)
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
    axes[0].set_xticklabels([f"$S_{{\\mathrm{{small}}}}$\n({fmt_pt(params_m[0], 2)}M)", f"$S_{{\\mathrm{{large}}}}$\n({fmt_pt(params_m[1], 2)}M)"])
    axes[0].set_xlabel("Tamanho do Estudante (Parâmetros)")
    axes[0].set_ylabel("Ganho da Destilação $(C - B)$ em p.p. (SVM Linear)")
    axes[0].set_title("Ganho $(C - B)$ vs. Capacidade (100% Dados Não Rotulados)")
    axes[0].legend(loc="best", frameon=True)

    lbl_50 = f"50% Não Rotulados ({fmt_pt(n_tr_50 / 1000.0, 1)}k)"
    lbl_100 = f"100% Não Rotulados ({fmt_pt(n_tr_100 / 1000.0, 1)}k)"
    for dtag, ls_style, dlabel in [("data50", "--", lbl_50), ("main100", "-", lbl_100)]:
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
                label=f"{dlabel} ({frac_names[fk]})"
            )
    axes[1].axhline(0.0, color="black", ls="--", lw=1.1, alpha=0.7)
    axes[1].set_xticks(params_m)
    axes[1].set_xticklabels([f"$S_{{\\mathrm{{small}}}}$\n({fmt_pt(params_m[0], 2)}M)", f"$S_{{\\mathrm{{large}}}}$\n({fmt_pt(params_m[1], 2)}M)"])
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
    vis_idx = rng.choice(len(y_te), size=min(2000, len(y_te)), replace=False)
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
        ax.scatter(proj[:, 0], proj[:, 1], c=vis_y, cmap=cmap, s=9, alpha=0.78, vmin=0, vmax=9)
        ax.set_title(f"{ptitle}\nSVM Lin: {fmt_pt(lin_val, 1)}% | NMI: {fmt_pt(nmi_val, 3)}", fontsize=10.0)
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap(i), markersize=7, label=EUROSAT_CLASSES[i]) for i in range(10)]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.10), frameon=True, fontsize=8.8)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "painel_tsne_4linhas.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "painel_tsne_4linhas.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------
    # Figure 4: Seed-Averaged Training Loss & Dynamic Compute Cost Plot
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    seeds_map = {"small": [42, 43, 44], "large": [42, 43]}
    for row_id, col, lbl_pref in [("B", colors["B"], "Linha B (VICReg)"), ("C", colors["C"], "Linha C (Destilação)")]:
        for var, ls in [("small", "-"), ("large", "--")]:
            seed_curves = []
            eps = None
            for sd in seeds_map[var]:
                with open(f"./outputs/logs/row{row_id}_data100_{var}_seed{sd}.json") as f:
                    lg = json.load(f)
                eps = [h["epoch"] for h in lg["history"]]
                lss = np.array([h["loss"] for h in lg["history"]], dtype=np.float64)
                seed_curves.append(lss / (lss[0] + 1e-12))
            mean_curve = np.mean(seed_curves, axis=0)
            axes[0].plot(eps, mean_curve, linestyle=ls, color=col, lw=2.0, label=f"{lbl_pref} ($S_{{\\mathrm{{{var}}}}}$)")
    axes[0].set_xlabel("Época de Treinamento")
    axes[0].set_ylabel("Perda Relativa Média ($\\mathcal{L}_t / \\mathcal{L}_1$)")
    axes[0].set_title("Convergência do Treinamento (100% Não Rotulados)")
    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)

    d_ceil = summary["D"]["fractions"]["1.0"]["lin_mean"]
    pts = [
        ("A ($S_{\\mathrm{small}}$)", 0.0, summary["A"]["small"]["fractions"]["1.0"]["lin_mean"], colors["A"], "d", (7, -3)),
        ("A ($S_{\\mathrm{large}}$)", 0.0, summary["A"]["large"]["fractions"]["1.0"]["lin_mean"], colors["A"], "D", (7, -3)),
        ("B ($S_{\\mathrm{small}}$)", summary["timing"]["main100"]["small"]["B_min"], summary["main100"]["small"]["B"]["fractions"]["1.0"]["lin_mean"], colors["B"], "^", (7, 4)),
        ("B ($S_{\\mathrm{large}}$)", summary["timing"]["main100"]["large"]["B_min"], summary["main100"]["large"]["B"]["fractions"]["1.0"]["lin_mean"], colors["B"], "v", (-58, -14)),
        ("C ($S_{\\mathrm{small}}$)", summary["timing"]["main100"]["small"]["C_min"], summary["main100"]["small"]["C"]["fractions"]["1.0"]["lin_mean"], colors["C"], "o", (-24, -16)),
        ("C ($S_{\\mathrm{large}}$)", summary["timing"]["main100"]["large"]["C_min"], summary["main100"]["large"]["C"]["fractions"]["1.0"]["lin_mean"], colors["C"], "s", (-58, -16)),
    ]
    t_vals = [p[1] for p in pts]
    acc_vals = [p[2] for p in pts] + [d_ceil]
    for name, t_min, acc_v, col, mk, offset in pts:
        axes[1].scatter([t_min], [acc_v], color=col, marker=mk, s=90, zorder=4)
        axes[1].annotate(name, (t_min, acc_v), textcoords="offset points", xytext=offset, fontsize=8.8)
    axes[1].axhline(
        d_ceil, color=colors["D"], ls="--", lw=1.6,
        label=f"Teto Linha D (Professor ViT-S/16: {fmt_pt(d_ceil, 1)}%)"
    )
    t_span = max(t_vals) - min(t_vals) if max(t_vals) > 0 else 10.0
    acc_span = max(acc_vals) - min(acc_vals) if max(acc_vals) > min(acc_vals) else 10.0
    axes[1].set_xlim(min(t_vals) - 0.08 * t_span, max(t_vals) + 0.14 * t_span)
    axes[1].set_ylim(min(acc_vals) - 0.08 * acc_span, max(acc_vals) + 0.08 * acc_span)
    axes[1].set_xlabel(f"Tempo Local de Treino por Execução em {hw_label} (min)")
    axes[1].set_ylabel("Acurácia SVM Linear a 100% Rótulos (%)")
    axes[1].set_title("Custo Computacional Local vs. Qualidade da Representação")
    axes[1].legend(loc="lower right", frameon=True)

    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "convergencia_e_custo.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "convergencia_e_custo.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="MO433 Phase 4 Probing & Figures Runner")
    parser.add_argument("--force", action="store_true", help="Force re-running 5-fold SVM hyperparameter CV")
    parser.add_argument("--n_jobs", type=int, default=6, help="Parallel workers across encoder checkpoints")
    args = parser.parse_args()

    os.makedirs("./outputs/results", exist_ok=True)
    subsets = load_label_subsets("./data/label_subsets.pkl")

    with open("./outputs/logs/week1_2_summary.json", "r") as f:
        w12 = json.load(f)

    hw_label = w12.get("hardware") or get_hardware_label(get_device())

    print("[Step 1/4] Selecting & freezing SVM hyperparameters via 5-fold CV on Row B (S_small, seed=42)...", flush=True)
    b_tr_f, b_tr_y, _, _ = load_cached_npz("rowB_data100_small_seed42")
    svm_hparams = tune_svm_hyperparameters(
        b_tr_f, b_tr_y,
        save_path="./outputs/results/frozen_svm_hparams.json",
        source_tag="rowB_data100_small_seed42",
        force=args.force,
    )
    print(f"  • Frozen SVM hyperparameters: {svm_hparams}", flush=True)

    # Collect all 26 encoder tags to probe in parallel
    all_tags = ["rowD_teacher"]
    for variant, seeds in [("small", [42, 43, 44]), ("large", [42, 43])]:
        for sd in seeds:
            all_tags.append(f"rowA_{variant}_seed{sd}")
    for dtag in ["data100", "data50"]:
        for variant, seeds in [("small", [42, 43, 44]), ("large", [42, 43])]:
            for row in ["B", "C"]:
                for sd in seeds:
                    all_tags.append(f"row{row}_{dtag}_{variant}_seed{sd}")

    print(f"\n[Step 2/4] Probing all {len(all_tags)} cached encoders in parallel (n_jobs={args.n_jobs})...", flush=True)
    probed_pairs = Parallel(n_jobs=args.n_jobs, prefer="processes")(
        delayed(probe_single_tag)(t, subsets, svm_hparams) for t in all_tags
    )
    probed_map = dict(probed_pairs)

    total_non_conv = sum(v["non_converged_linear_svm_fits"] for v in probed_map.values())
    print(f"  • Completed all probes! Non-converged LinearSVC fits across entire study: {total_non_conv}", flush=True)

    print("\n[Step 3/4] Aggregating metrics (sample std ddof=1) and exporting CSV/JSON tables...", flush=True)
    d_agg = aggregate_across_seeds({42: probed_map["rowD_teacher"]})

    a_agg = {}
    for variant, seeds in [("small", [42, 43, 44]), ("large", [42, 43])]:
        a_agg[variant] = aggregate_across_seeds({sd: probed_map[f"rowA_{variant}_seed{sd}"] for sd in seeds})

    exp_agg = {"main100": {}, "ablation50": {}}
    timing = {"main100": {}, "ablation50": {}}

    for exp_key, dtag in [("main100", "data100"), ("ablation50", "data50")]:
        for variant, seeds in [("small", [42, 43, 44]), ("large", [42, 43])]:
            exp_agg[exp_key][variant] = {}
            timing[exp_key][variant] = {}
            for row in ["B", "C"]:
                s_runs = {}
                mins, t_mins = [], []
                for sd in seeds:
                    tag = f"row{row}_{dtag}_{variant}_seed{sd}"
                    s_runs[sd] = probed_map[tag]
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
        "hardware": hw_label,
        "std_ddof": 1,
        "knn_rule": "min(20, min_class_count_in_subset)",
        "rbf_subsample_threshold": 10000,
        "total_non_converged_linear_svm_fits": int(total_non_conv),
        "splits": w12["splits"],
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

    # Export main comparison CSV table (with FeatDim column)
    csv_path = "./outputs/results/main_results_table.csv"
    with open(csv_path, "w", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow([
            "Row", "StudentSize", "FeatDim", "Params_M", "FLOPs_M", "Latency_B64_ms",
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
                    rname, var, pf["feat_dim"], pf["params"]["total_millions"], pf["flops"]["mflops_per_image"],
                    pf["latency_b64"]["batch_ms"], fk,
                    fd["knn_mean"], fd["knn_std"], fd["lin_mean"], fd["lin_std"],
                    fd["rbf_mean"], fd["rbf_std"], agg["nmi_mean"], agg["ari_mean"],
                ])

    # Export ablation CSV table (50% vs 100% unlabeled data)
    abl_csv_path = "./outputs/results/ablation_results_table.csv"
    with open(abl_csv_path, "w", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow([
            "UnlabeledFraction", "StudentSize", "FeatDim", "LabelFraction",
            "RowB_LinearSVM_Mean", "RowB_LinearSVM_Std",
            "RowC_LinearSVM_Mean", "RowC_LinearSVM_Std",
            "Gap_C_minus_B_pp"
        ])
        for u_frac, exp_k in [("0.50", "ablation50"), ("1.00", "main100")]:
            for variant, p_key in [("small", "S_small"), ("large", "S_large")]:
                pf = w12["architecture_profiles"][p_key]
                for fk in ["0.01", "0.1", "0.5", "1.0"]:
                    b_fd = exp_agg[exp_k][variant]["B"]["fractions"][fk]
                    c_fd = exp_agg[exp_k][variant]["C"]["fractions"][fk]
                    gap = round(c_fd["lin_mean"] - b_fd["lin_mean"], 2)
                    writer.writerow([
                        u_frac, variant, pf["feat_dim"], fk,
                        b_fd["lin_mean"], b_fd["lin_std"],
                        c_fd["lin_mean"], c_fd["lin_std"],
                        gap,
                    ])

    print("\n[Step 4/4] Generating data-driven publication figures in ./report/figs/...", flush=True)
    make_plots(full_summary, fig_dir="./report/figs")
    print("All probing tables and figures successfully generated!", flush=True)


if __name__ == "__main__":
    main()
