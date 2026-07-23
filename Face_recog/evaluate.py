# =============================================================================
# evaluate.py  –  Full evaluation suite for both Siamese and Classifier models
# =============================================================================

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import tensorflow as tf
from tensorflow import keras

import config
from data_loader import load_lfw_classification, make_pairs


# ---------------------------------------------------------------------------
# Load artefacts
# ---------------------------------------------------------------------------

def load_models():
    print("[Load] Loading models …")
    custom_objects = {}  # add ContrastiveLoss if needed
    siamese  = keras.models.load_model(
        config.SIAMESE_MODEL_PATH,
        compile=False,
    )
    embedding = keras.models.load_model(
        config.EMBEDDING_MODEL_PATH,
        compile=False,
    )
    classifier = keras.models.load_model(
        config.CLASSIFIER_MODEL_PATH,
        compile=False,
    )
    with open(config.LABEL_ENCODER_PATH, "rb") as f:
        le = pickle.load(f)
    return siamese, embedding, classifier, le


# ---------------------------------------------------------------------------
# Helper: confusion matrix plot
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_true, y_pred, class_names, title, save_path,
                           top_n: int = 20):
    """Plot top_n most-frequent classes for readability."""
    unique, counts = np.unique(y_true, return_counts=True)
    top_classes = unique[np.argsort(-counts)[:top_n]]

    mask = np.isin(y_true, top_classes) & np.isin(y_pred, top_classes)
    yt = y_true[mask]
    yp = y_pred[mask]

    # Re-index to 0..top_n-1
    mapping = {c: i for i, c in enumerate(top_classes)}
    yt_r = np.vectorize(mapping.get)(yt)
    yp_r = np.vectorize(mapping.get)(yp)
    names_top = [class_names[i].split()[-1][:12] for i in top_classes]

    cm = confusion_matrix(yt_r, yp_r, labels=range(top_n))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=names_top, yticklabels=names_top,
        ax=ax, linewidths=0.5,
    )
    ax.set_title(f"{title} (top {top_n} classes)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] Confusion matrix → {save_path}")


# ---------------------------------------------------------------------------
# Helper: ROC curve
# ---------------------------------------------------------------------------

def plot_roc(y_true, y_score, title, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    # Equal Error Rate
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, linewidth=2,
            label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.scatter(fpr[eer_idx], tpr[eer_idx], s=80, color="red",
               zorder=5, label=f"EER = {eer:.4f}")
    ax.set_title(title)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] ROC curve → {save_path}")
    return roc_auc, eer


# ---------------------------------------------------------------------------
# Helper: Precision-Recall curve
# ---------------------------------------------------------------------------

def plot_pr_curve(y_true, y_score, title, save_path):
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision, linewidth=2,
            label=f"AP = {ap:.4f}")
    ax.set_title(title)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] PR curve → {save_path}")


# ---------------------------------------------------------------------------
# Helper: t-SNE / PCA embedding visualisation
# ---------------------------------------------------------------------------

def plot_embeddings(embeddings, labels, class_names,
                    method: str = "tsne", n_classes: int = 15,
                    save_path: str = ""):
    # Select top-n most frequent classes for clarity
    unique, counts = np.unique(labels, return_counts=True)
    top_idx = unique[np.argsort(-counts)[:n_classes]]
    mask = np.isin(labels, top_idx)
    emb_sub = embeddings[mask]
    lbl_sub = labels[mask]

    if method == "tsne":
        reducer = TSNE(n_components=2, random_state=config.RANDOM_SEED,
                       perplexity=30, n_iter=1000)
        coords = reducer.fit_transform(emb_sub)
    else:
        reducer = PCA(n_components=2, random_state=config.RANDOM_SEED)
        coords = reducer.fit_transform(emb_sub)

    cmap = plt.cm.get_cmap("tab20", n_classes)
    fig, ax = plt.subplots(figsize=(10, 8))
    for k, cls in enumerate(top_idx):
        m = lbl_sub == cls
        ax.scatter(coords[m, 0], coords[m, 1],
                   color=cmap(k), label=class_names[cls].split()[-1],
                   alpha=0.7, s=20)
    ax.legend(markerscale=2, fontsize=7, loc="best", ncol=2)
    ax.set_title(f"Face Embeddings – {method.upper()}")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] Embedding visualisation → {save_path}")


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  LFW FACE RECOGNITION — FULL EVALUATION")
    print("=" * 60)

    # ── Load data ─────────────────────────────────────────────────
    (X_train, y_train), (X_val, y_val), (X_test, y_test), le, class_names = \
        load_lfw_classification()

    # ── Load models ───────────────────────────────────────────────
    siamese, embedding, classifier, _ = load_models()

    # ==============================================================
    # A.  Siamese / Verification evaluation
    # ==============================================================
    print("\n── Siamese Verification Evaluation ──────────────────────")

    A_test, B_test, lbl_test = make_pairs(X_test, y_test, pairs_per_class=5)

    scores = siamese.predict([A_test, B_test], batch_size=config.BATCH_SIZE,
                             verbose=1).squeeze()

    roc_auc, eer = plot_roc(
        lbl_test, scores,
        "Siamese Verification – ROC Curve",
        os.path.join(config.PLOT_DIR, "siam_roc.png"),
    )
    print(f"  ROC-AUC : {roc_auc:.4f}")
    print(f"  EER     : {eer:.4f}")

    plot_pr_curve(
        lbl_test, scores,
        "Siamese Verification – Precision-Recall",
        os.path.join(config.PLOT_DIR, "siam_pr.png"),
    )

    # Threshold sweep for accuracy
    thresholds = np.linspace(0, 1, 200)
    accs = [(lbl_test == (scores >= t).astype(float)).mean()
            for t in thresholds]
    best_t = thresholds[np.argmax(accs)]
    best_acc = max(accs)
    print(f"  Best threshold : {best_t:.3f}  →  Accuracy: {best_acc:.4f}")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, accs, linewidth=2)
    ax.axvline(best_t, color="red", linestyle="--",
               label=f"Best θ={best_t:.3f}  acc={best_acc:.4f}")
    ax.set_title("Siamese – Accuracy vs. Threshold")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOT_DIR, "siam_threshold.png"), dpi=150)
    plt.close()

    # ==============================================================
    # B.  Classifier / Identification evaluation
    # ==============================================================
    print("\n── Classifier Identification Evaluation ─────────────────")

    y_pred_prob = classifier.predict(X_test, batch_size=config.BATCH_SIZE,
                                     verbose=1)
    y_pred      = np.argmax(y_pred_prob, axis=1)

    acc     = (y_pred == y_test).mean()
    top5    = np.mean([
        y_test[i] in np.argsort(y_pred_prob[i])[-5:]
        for i in range(len(y_test))
    ])
    print(f"  Top-1 Accuracy : {acc:.4f}")
    print(f"  Top-5 Accuracy : {top5:.4f}")
    print("\n  Classification Report:")
    # Only show classes present in y_test
    present = np.unique(y_test)
    print(classification_report(
        y_test, y_pred,
        labels=present,
        target_names=[class_names[i] for i in present],
        zero_division=0,
    ))

    plot_confusion_matrix(
        y_test, y_pred, class_names,
        "Face Identification",
        os.path.join(config.PLOT_DIR, "cls_confusion.png"),
    )

    # ==============================================================
    # C.  Embedding space visualisation
    # ==============================================================
    print("\n── Embedding Space Visualisation ────────────────────────")

    embeddings = embedding.predict(X_test, batch_size=config.BATCH_SIZE,
                                   verbose=1)

    plot_embeddings(
        embeddings, y_test, class_names,
        method="tsne",
        save_path=os.path.join(config.PLOT_DIR, "emb_tsne.png"),
    )
    plot_embeddings(
        embeddings, y_test, class_names,
        method="pca",
        save_path=os.path.join(config.PLOT_DIR, "emb_pca.png"),
    )

    print("\n[Done] All evaluation plots saved to:", config.PLOT_DIR)


if __name__ == "__main__":
    main()
