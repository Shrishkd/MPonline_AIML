# =============================================================================
# inference.py  –  Real-world inference: verify a pair OR identify a face
# =============================================================================

import os
import sys
import pickle
import argparse
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

import config


# ---------------------------------------------------------------------------
# Load models (lazy-cached)
# ---------------------------------------------------------------------------
_cache = {}


def _load_model(key: str, path: str):
    if key not in _cache:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model not found at {path}. "
                "Please run train_siamese.py and/or train_classifier.py first."
            )
        _cache[key] = keras.models.load_model(path, compile=False)
    return _cache[key]


def get_embedding_model():
    return _load_model("embedding", config.EMBEDDING_MODEL_PATH)


def get_siamese_model():
    return _load_model("siamese", config.SIAMESE_MODEL_PATH)


def get_classifier_model():
    return _load_model("classifier", config.CLASSIFIER_MODEL_PATH)


def get_label_encoder():
    if "le" not in _cache:
        with open(config.LABEL_ENCODER_PATH, "rb") as f:
            _cache["le"] = pickle.load(f)
    return _cache["le"]


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess_image(img_input) -> np.ndarray:
    """
    Accept a file path (str), a BGR numpy array (from cv2.imread),
    or a float32 array already in [0,1].

    Returns: float32 array of shape (H, W, C) normalised to [0,1].
    """
    if isinstance(img_input, str):
        img = cv2.imread(img_input, cv2.IMREAD_GRAYSCALE
                         if config.COLOR_MODE == "grayscale"
                         else cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot read image: {img_input}")
    else:
        img = img_input.copy()
        if config.COLOR_MODE == "grayscale" and img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Resize
    H, W = config.RESIZED_IMAGE_SIZE
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

    # Normalise
    img = img.astype(np.float32)
    if img.max() > 1.0:
        img /= 255.0

    # Channel dim
    if img.ndim == 2:
        img = img[..., np.newaxis]

    return img


def batch_preprocess(paths_or_arrays) -> np.ndarray:
    return np.array([preprocess_image(p) for p in paths_or_arrays])


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

def get_embedding(img_input) -> np.ndarray:
    """Return the L2-normalised embedding vector for one image."""
    model = get_embedding_model()
    img = preprocess_image(img_input)
    img_batch = img[np.newaxis, ...]           # (1, H, W, C)
    emb = model.predict(img_batch, verbose=0)  # (1, D)
    return emb[0]


def verify(img_a, img_b, threshold: float = 0.5) -> dict:
    """
    Verify whether two images show the same person.

    Returns
    -------
    dict with keys: score, is_same, distance
    """
    siamese = get_siamese_model()
    a = preprocess_image(img_a)[np.newaxis]
    b = preprocess_image(img_b)[np.newaxis]
    score = float(siamese.predict([a, b], verbose=0)[0][0])
    emb_a = get_embedding(img_a)
    emb_b = get_embedding(img_b)
    dist  = float(np.linalg.norm(emb_a - emb_b))
    return {
        "similarity_score": score,
        "euclidean_distance": dist,
        "is_same_person": score >= threshold,
        "threshold_used": threshold,
    }


def identify(img_input, top_k: int = 5) -> list:
    """
    Identify the person in the image (closed-set recognition).

    Returns
    -------
    List of (name, probability) tuples, sorted by descending probability.
    """
    clf   = get_classifier_model()
    le    = get_label_encoder()
    img   = preprocess_image(img_input)[np.newaxis]
    probs = clf.predict(img, verbose=0)[0]          # (num_classes,)
    top_k_idx = np.argsort(-probs)[:top_k]
    results = []
    for idx in top_k_idx:
        name = le.inverse_transform([idx])[0] if hasattr(le, "inverse_transform") \
               else str(idx)
        results.append({"name": str(name), "probability": float(probs[idx])})
    return results


# ---------------------------------------------------------------------------
# Demo visualisation helpers
# ---------------------------------------------------------------------------

def show_verification(img_a, img_b, result: dict, save_path: str = ""):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, img, title in zip(axes, [img_a, img_b], ["Image A", "Image B"]):
        disp = preprocess_image(img).squeeze()
        ax.imshow(disp, cmap="gray" if config.COLOR_MODE == "grayscale" else None)
        ax.set_title(title)
        ax.axis("off")

    verdict = "✓ SAME PERSON" if result["is_same_person"] else "✗ DIFFERENT"
    color   = "#27ae60" if result["is_same_person"] else "#e74c3c"
    fig.suptitle(
        f"{verdict}\nSimilarity: {result['similarity_score']:.4f}  "
        f"  Distance: {result['euclidean_distance']:.4f}",
        color=color, fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[Inference] Saved verification plot → {save_path}")
    else:
        plt.show()
    plt.close()


def show_identification(img_input, results: list, save_path: str = ""):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    disp = preprocess_image(img_input).squeeze()
    axes[0].imshow(disp, cmap="gray" if config.COLOR_MODE == "grayscale" else None)
    axes[0].set_title("Query Image")
    axes[0].axis("off")

    names = [r["name"].split()[-1] for r in results]
    probs = [r["probability"] for r in results]
    colors = ["#2ecc71" if i == 0 else "#3498db" for i in range(len(names))]
    axes[1].barh(names[::-1], probs[::-1], color=colors[::-1])
    axes[1].set_xlabel("Probability")
    axes[1].set_title("Top-k Predictions")
    axes[1].set_xlim(0, 1)
    for i, (n, p) in enumerate(zip(names[::-1], probs[::-1])):
        axes[1].text(p + 0.01, i, f"{p:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[Inference] Saved identification plot → {save_path}")
    else:
        plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Demo using LFW test images
# ---------------------------------------------------------------------------

def demo_on_lfw():
    """Run a quick demo using random images from the LFW test split."""
    from data_loader import load_lfw_classification

    print("[Demo] Loading LFW test split …")
    (_, _), (_, _), (X_test, y_test), le, class_names = \
        load_lfw_classification()

    rng = np.random.default_rng(0)
    unique_classes = np.unique(y_test)

    # ── Verification demo ──────────────────────────────────────────
    print("\n── Verification Demo ─────────────────────────────────────")

    # Positive pair
    cls = rng.choice([c for c in unique_classes
                      if (y_test == c).sum() >= 2])
    idxs = np.where(y_test == cls)[0]
    i, j = rng.choice(idxs, 2, replace=False)
    result = verify(X_test[i], X_test[j])
    print(f"  Same person pair  → {result}")
    show_verification(
        X_test[i], X_test[j], result,
        save_path=os.path.join(config.PLOT_DIR, "demo_verify_same.png"),
    )

    # Negative pair
    cls_a, cls_b = rng.choice(unique_classes, 2, replace=False)
    i = rng.choice(np.where(y_test == cls_a)[0])
    j = rng.choice(np.where(y_test == cls_b)[0])
    result = verify(X_test[i], X_test[j])
    print(f"  Different person  → {result}")
    show_verification(
        X_test[i], X_test[j], result,
        save_path=os.path.join(config.PLOT_DIR, "demo_verify_diff.png"),
    )

    # ── Identification demo ────────────────────────────────────────
    print("\n── Identification Demo ───────────────────────────────────")
    i = rng.choice(len(X_test))
    true_name = class_names[y_test[i]]
    preds = identify(X_test[i], top_k=5)
    print(f"  True identity: {true_name}")
    for p in preds:
        print(f"    {p['name']:30s}  {p['probability']:.4f}")
    show_identification(
        X_test[i], preds,
        save_path=os.path.join(config.PLOT_DIR, "demo_identify.png"),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="LFW Face Recognition – Inference CLI"
    )
    sub = p.add_subparsers(dest="task")

    # verify
    v = sub.add_parser("verify", help="Verify two face images")
    v.add_argument("image_a", help="Path to image A")
    v.add_argument("image_b", help="Path to image B")
    v.add_argument("--threshold", type=float, default=0.5)
    v.add_argument("--save", default="", help="Save plot to path")

    # identify
    i = sub.add_parser("identify", help="Identify person in image")
    i.add_argument("image", help="Path to query image")
    i.add_argument("--top_k", type=int, default=5)
    i.add_argument("--save", default="", help="Save plot to path")

    # demo
    sub.add_parser("demo", help="Run demo on LFW test images")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.task == "verify":
        result = verify(args.image_a, args.image_b, args.threshold)
        print("\n[Result]")
        for k, v in result.items():
            print(f"  {k}: {v}")
        show_verification(args.image_a, args.image_b, result,
                          save_path=args.save)

    elif args.task == "identify":
        preds = identify(args.image, args.top_k)
        print("\n[Result] Top predictions:")
        for p in preds:
            print(f"  {p['name']:30s}  {p['probability']:.4f}")
        show_identification(args.image, preds, save_path=args.save)

    elif args.task == "demo":
        demo_on_lfw()

    else:
        print("No task specified. Run with --help for usage.")
        demo_on_lfw()
