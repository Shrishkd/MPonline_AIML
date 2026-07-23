# =============================================================================
# utils.py  –  Shared utilities: augmentation helpers, visualisations, metrics
# =============================================================================

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

import config


# ---------------------------------------------------------------------------
# Image display utilities
# ---------------------------------------------------------------------------

def show_sample_images(images: np.ndarray, labels: np.ndarray,
                       class_names, n: int = 20,
                       save_path: str = ""):
    """Display a grid of sample images with their class labels."""
    n = min(n, len(images))
    cols = min(n, 5)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    axes = axes.flatten() if rows > 1 else [axes] if cols == 1 else axes

    rng = np.random.default_rng(0)
    idxs = rng.choice(len(images), n, replace=False)

    for ax, idx in zip(axes, idxs):
        img = images[idx].squeeze()
        ax.imshow(img, cmap="gray" if config.COLOR_MODE == "grayscale" else None)
        name = class_names[labels[idx]] if class_names is not None else str(labels[idx])
        ax.set_title(name.split()[-1][:12], fontsize=8)
        ax.axis("off")

    # Hide unused axes
    for ax in axes[n:]:
        ax.set_visible(False)

    plt.suptitle("Sample LFW Images", fontsize=12, y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Sample images → {save_path}")
    else:
        plt.show()
    plt.close()


def show_pair_examples(A: np.ndarray, B: np.ndarray,
                       labels: np.ndarray, n_pairs: int = 6,
                       save_path: str = ""):
    """Show positive and negative pair examples side by side."""
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]

    n_show = min(n_pairs // 2, min(len(pos_idx), len(neg_idx)))
    rng = np.random.default_rng(1)
    pos_sel = rng.choice(pos_idx, n_show, replace=False)
    neg_sel = rng.choice(neg_idx, n_show, replace=False)

    sel = np.concatenate([pos_sel, neg_sel])
    sel_lbl = np.concatenate([np.ones(n_show), np.zeros(n_show)])

    fig, axes = plt.subplots(len(sel), 2,
                             figsize=(5, len(sel) * 2.5))
    if len(sel) == 1:
        axes = axes[np.newaxis, :]

    for row, (idx, lbl) in enumerate(zip(sel, sel_lbl)):
        for col, img_arr in enumerate([A, B]):
            img = img_arr[idx].squeeze()
            axes[row, col].imshow(
                img,
                cmap="gray" if config.COLOR_MODE == "grayscale" else None,
            )
            axes[row, col].axis("off")
        color = "#2ecc71" if lbl == 1 else "#e74c3c"
        label = "Same ✓" if lbl == 1 else "Different ✗"
        axes[row, 0].set_ylabel(label, color=color,
                                fontsize=10, fontweight="bold")

    plt.suptitle("Pair Examples", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Pair examples → {save_path}")
    else:
        plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Class distribution plot
# ---------------------------------------------------------------------------

def plot_class_distribution(labels: np.ndarray, class_names,
                             top_n: int = 20, save_path: str = ""):
    unique, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)[:top_n]
    top_names  = [class_names[u].split()[-1][:14] for u in unique[order]]
    top_counts = counts[order]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(range(top_n), top_counts, color="#3498db", edgecolor="white")
    ax.set_xticks(range(top_n))
    ax.set_xticklabels(top_names, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Number of Images")
    ax.set_title(f"Top-{top_n} Identities by Image Count (LFW)")
    ax.grid(axis="y", alpha=0.3)

    for bar, cnt in zip(bars, top_counts):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5, str(cnt),
                ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[Plot] Class distribution → {save_path}")
    else:
        plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Pixel statistics / histogram
# ---------------------------------------------------------------------------

def plot_pixel_histogram(images: np.ndarray, save_path: str = ""):
    flat = images.ravel()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(flat, bins=64, color="#2980b9", edgecolor="white", alpha=0.85)
    ax.set_title("Pixel Intensity Distribution")
    ax.set_xlabel("Pixel Value")
    ax.set_ylabel("Frequency")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[Plot] Pixel histogram → {save_path}")
    else:
        plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Model parameter count
# ---------------------------------------------------------------------------

def count_params(model) -> dict:
    total     = model.count_params()
    trainable = sum(
        np.prod(w.shape) for w in model.trainable_weights
    )
    non_train = total - trainable
    return {
        "total":         total,
        "trainable":     trainable,
        "non_trainable": non_train,
    }


# ---------------------------------------------------------------------------
# Cosine similarity between two embedding vectors
# ---------------------------------------------------------------------------

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(np.dot(a, b))
