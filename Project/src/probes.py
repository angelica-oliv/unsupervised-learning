"""Probing evaluations and unsupervised diagnostics for MO433 Project.
Implements Section 3.6 & 3.7 with strict fairness:
1. Feature extraction with deterministic transform and disk caching (supports --force).
2. Standardized preprocessing: L2-norm + StandardScaler fitted strictly on the training subset.
3. Hyperparameter selection via 5-fold CV strictly within the 100% training split on Row B once,
   validated against feature dimension/source tag, then frozen identically across all encoders.
4. Probes: k-NN (cosine metric on L2-normalized features, k = min(20, min_class_count)),
   Linear SVM (tracking convergence), and RBF SVM.
5. Unsupervised Diagnostics: per-dimension L2 std check, k-Means (NMI & ARI on L2-normalized
   test features), and 2D t-SNE & UMAP projections with identical parameters across encoders.
"""

import hashlib
import json
import os
import warnings
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, normalized_mutual_info_score, adjusted_rand_score
from sklearn.manifold import TSNE
from sklearn.exceptions import ConvergenceWarning


def l2_normalize(X: np.ndarray) -> np.ndarray:
    """Applies row-wise L2 normalization."""
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return X / norms


@torch.no_grad()
def extract_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    cache_path: str = None,
    force: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts deterministic features with model strictly in eval() mode and caches to disk."""
    if not force and cache_path is not None and os.path.exists(cache_path):
        data = np.load(cache_path)
        return data["feats"], data["labels"]

    model.eval()
    model = model.to(device)

    feats_list = []
    labels_list = []

    for images, labels in loader:
        images = images.to(device)
        out = model(images)
        feats_list.append(out.detach().cpu().numpy().copy())
        labels_list.append(labels.detach().cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels))

    feats = np.concatenate(feats_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)

    if cache_path is not None:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez_compressed(cache_path, feats=feats, labels=labels)

    return feats, labels


def preprocess_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Standardizes representations for SVM probes:
    1. L2-normalize each feature vector.
    2. Fit StandardScaler strictly on the training split subset, then transform both.
    """
    X_train_norm = l2_normalize(X_train)
    X_test_norm = l2_normalize(X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_norm)
    X_test_scaled = scaler.transform(X_test_norm)

    return X_train_scaled, X_test_scaled


def check_embedding_std(embeddings: np.ndarray) -> Dict[str, float]:
    """Computes per-dimension standard deviation of L2-normalized embeddings (collapse check)."""
    norm_emb = l2_normalize(embeddings)
    per_dim_std = np.std(norm_emb, axis=0)
    return {
        "mean_std": float(np.mean(per_dim_std)),
        "min_std": float(np.min(per_dim_std)),
        "max_std": float(np.max(per_dim_std)),
        "is_collapsed": bool(np.mean(per_dim_std) < 1e-3),
    }


def tune_svm_hyperparameters(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    save_path: str = "./outputs/results/frozen_svm_hparams.json",
    source_tag: str = "rowB_data100_small_seed42",
    max_cv_samples: int = 8000,
    force: bool = False,
) -> Dict:
    """Selects LinearSVC (C) and RBF SVC (C, gamma) ONCE via 5-fold CV within the training split
    on Row B at 100% labels, validating feature SHA-256 and metadata before reuse.
    """
    feat_sha256 = hashlib.sha256(np.ascontiguousarray(X_train_raw).tobytes()).hexdigest()[:16]
    if not force and os.path.exists(save_path):
        with open(save_path, "r") as f:
            cached = json.load(f)
        if (
            cached.get("n_features") == X_train_raw.shape[1]
            and cached.get("source_tag") == source_tag
            and cached.get("source_feat_sha256") == feat_sha256
        ):
            return cached

    if len(y_train) > max_cv_samples:
        idx, _ = train_test_split(
            np.arange(len(y_train)),
            train_size=max_cv_samples,
            stratify=y_train,
            random_state=42,
        )
        X_sub = X_train_raw[idx]
        y_sub = y_train[idx]
    else:
        X_sub = X_train_raw
        y_sub = y_train

    X_norm = l2_normalize(X_sub)
    X_scaled = StandardScaler().fit_transform(X_norm)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    best_lin_c = 1.0
    best_lin_score = -1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for c_val in [0.01, 0.1, 1.0, 10.0]:
            clf = LinearSVC(C=c_val, max_iter=5000, random_state=42, dual="auto")
            scores = cross_val_score(clf, X_scaled, y_sub, cv=skf, scoring="accuracy", n_jobs=-1)
            mean_sc = float(np.mean(scores))
            if mean_sc > best_lin_score:
                best_lin_score = mean_sc
                best_lin_c = c_val

    best_rbf_c = 1.0
    best_rbf_gamma = "scale"
    best_rbf_score = -1.0
    for c_val in [0.5, 1.0, 5.0, 10.0]:
        for g_val in ["scale", 0.001, 0.01]:
            clf = SVC(kernel="rbf", C=c_val, gamma=g_val, random_state=42)
            scores = cross_val_score(clf, X_scaled, y_sub, cv=skf, scoring="accuracy", n_jobs=-1)
            mean_sc = float(np.mean(scores))
            if mean_sc > best_rbf_score:
                best_rbf_score = mean_sc
                best_rbf_c = c_val
                best_rbf_gamma = g_val

    result = {
        "source_tag": source_tag,
        "source_feat_sha256": feat_sha256,
        "n_features": int(X_train_raw.shape[1]),
        "linear_C": best_lin_c,
        "linear_cv_acc": round(best_lin_score, 5),
        "rbf_C": best_rbf_c,
        "rbf_gamma": best_rbf_gamma,
        "rbf_cv_acc": round(best_rbf_score, 5),
        "cv_samples": int(len(y_sub)),
    }
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(result, f, indent=2)
    return result


def evaluate_knn(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    num_classes: int = 10,
) -> float:
    """Evaluates k-NN probe with cosine distance on L2-normalized features using literal
    per-class minimum sample count: k = min(20, min_c n_c).
    """
    counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=num_classes)
    nonzero_counts = counts[counts > 0]
    n_per_class = max(1, int(nonzero_counts.min())) if len(nonzero_counts) > 0 else 1
    k = min(20, n_per_class)

    X_tr = l2_normalize(X_train_raw)
    X_te = l2_normalize(X_test_raw)

    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", n_jobs=1)
    knn.fit(X_tr, y_train)
    preds = knn.predict(X_te)
    return float(accuracy_score(y_test, preds))


def evaluate_linear_svm_with_status(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    C: float = 1.0,
) -> Tuple[float, bool]:
    """Evaluates LinearSVC probe with frozen C and tracks whether optimization converged."""
    converged = True
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf = LinearSVC(C=C, max_iter=5000, random_state=42, dual="auto")
        clf.fit(X_train_scaled, y_train)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            converged = False
    preds = clf.predict(X_test_scaled)
    return float(accuracy_score(y_test, preds)), converged


def evaluate_linear_svm(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    C: float = 1.0,
) -> float:
    """Evaluates LinearSVC probe with frozen C."""
    acc, _ = evaluate_linear_svm_with_status(X_train_scaled, y_train, X_test_scaled, y_test, C=C)
    return acc


def evaluate_rbf_svm(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    C: float = 1.0,
    gamma="scale",
    max_train_samples: int = 10000,
) -> float:
    """Evaluates RBF-kernel SVC probe with frozen C and gamma.

    Deterministically subsamples to max_train_samples=10000 whenever len(X_train) > 10000
    (which applies at both the 50% = 10,800 and 100% = 21,600 EuroSAT fractions).
    """
    if len(X_train_scaled) > max_train_samples:
        idx, _ = train_test_split(
            np.arange(len(y_train)),
            train_size=max_train_samples,
            stratify=y_train,
            random_state=42,
        )
        X_sub = X_train_scaled[idx]
        y_sub = y_train[idx]
    else:
        X_sub = X_train_scaled
        y_sub = y_train

    clf = SVC(kernel="rbf", C=C, gamma=gamma, random_state=42)
    clf.fit(X_sub, y_sub)
    preds = clf.predict(X_test_scaled)
    return float(accuracy_score(y_test, preds))


def evaluate_kmeans(
    embeddings: np.ndarray,
    true_labels: np.ndarray,
    n_clusters: int = 10,
    random_state: int = 42,
) -> Dict[str, float]:
    """Unsupervised k-Means clustering on L2-normalized test embeddings, scored with NMI & ARI."""
    norm_emb = l2_normalize(embeddings)
    with threadpool_limits(limits=1):
        kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
        cluster_preds = kmeans.fit_predict(norm_emb)
    return {
        "nmi": float(normalized_mutual_info_score(true_labels, cluster_preds)),
        "ari": float(adjusted_rand_score(true_labels, cluster_preds)),
    }


def compute_2d_tsne(
    embeddings: np.ndarray,
    indices: np.ndarray,
    random_state: int = 42,
) -> np.ndarray:
    """Computes 2D t-SNE on L2-normalized embeddings using identical sample indices & parameters."""
    norm_emb = l2_normalize(embeddings[indices])
    tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=random_state, max_iter=1000)
    return tsne.fit_transform(norm_emb)


def compute_2d_umap(
    embeddings: np.ndarray,
    indices: np.ndarray,
    random_state: int = 42,
) -> np.ndarray:
    """Computes 2D UMAP on L2-normalized embeddings using identical sample indices & parameters."""
    import umap
    norm_emb = l2_normalize(embeddings[indices])
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=random_state)
    return reducer.fit_transform(norm_emb)
