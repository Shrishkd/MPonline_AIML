# =============================================================================
# data_loader.py  –  Download / load LFW, build pair dataset
# =============================================================================

import os
import pickle
import numpy as np
from sklearn.datasets import fetch_lfw_people, fetch_lfw_pairs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import cv2
from tqdm import tqdm

import config


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _resize_images(images: np.ndarray, target_hw: tuple) -> np.ndarray:
    """Resize a batch of images (N, H, W) or (N, H, W, C) to target_hw."""
    resized = []
    for img in images:
        if img.ndim == 2:
            r = cv2.resize(img, (target_hw[1], target_hw[0]),
                           interpolation=cv2.INTER_AREA)
        else:
            r = cv2.resize(img, (target_hw[1], target_hw[0]),
                           interpolation=cv2.INTER_AREA)
        resized.append(r)
    return np.array(resized, dtype=np.float32)


def _normalise(images: np.ndarray) -> np.ndarray:
    """Scale pixel values to [0, 1]."""
    return images / 255.0


def _add_channel_dim(images: np.ndarray) -> np.ndarray:
    """Ensure images have a channel dimension: (N, H, W) → (N, H, W, 1)."""
    if images.ndim == 3:
        return images[..., np.newaxis]
    return images


# ---------------------------------------------------------------------------
# Classification dataset
# ---------------------------------------------------------------------------

def load_lfw_classification(
    min_faces: int  = config.LFW_MIN_FACES,
    target_hw: tuple = config.RESIZED_IMAGE_SIZE,
    color_mode: str  = config.COLOR_MODE,
    val_split: float = config.VALIDATION_SPLIT,
    test_split: float= config.TEST_SPLIT,
    random_seed: int = config.RANDOM_SEED,
):
    """
    Download (first run) and return the LFW dataset split into
    train / val / test with labels.

    Returns
    -------
    (X_train, y_train), (X_val, y_val), (X_test, y_test),
    label_encoder, class_names
    """
    print("[Data] Fetching LFW people dataset …")
    color = (color_mode == "rgb")
    lfw = fetch_lfw_people(
        min_faces_per_person=min_faces,
        resize=0.5,          # returns ~62×47
        color=color,
        data_home=config.DATA_DIR,
    )

    images = lfw.images          # (N, H, W) or (N, H, W, 3)
    labels = lfw.target          # integer class labels
    class_names = lfw.target_names

    print(f"[Data] Raw dataset: {images.shape[0]} images, "
          f"{len(class_names)} identities")

    # Resize
    images = _resize_images(images, target_hw)

    # Normalise
    images = _normalise(images)

    # Ensure channel dim
    images = _add_channel_dim(images)

    # Encode labels
    le = LabelEncoder()
    labels = le.fit_transform(labels)

    # Save encoder
    with open(config.LABEL_ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)

    # Stratified splits
    # First separate out the test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        images, labels,
        test_size=test_split,
        random_state=random_seed,
        stratify=labels,
    )

    # Then split temp into train/val
    relative_val = val_split / (1.0 - test_split)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=relative_val,
        random_state=random_seed,
        stratify=y_temp,
    )

    print(f"[Data] Train: {X_train.shape[0]}  |  "
          f"Val: {X_val.shape[0]}  |  Test: {X_test.shape[0]}")

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), le, class_names


# ---------------------------------------------------------------------------
# Verification (Siamese) pair dataset
# ---------------------------------------------------------------------------

def make_pairs(images: np.ndarray, labels: np.ndarray,
               pairs_per_class: int = config.PAIRS_PER_CLASS,
               random_seed: int     = config.RANDOM_SEED) -> tuple:
    """
    Build positive (same identity) and negative (different identity) pairs.

    Returns
    -------
    (pair_images_A, pair_images_B, pair_labels)
    where pair_labels = 1 for same person, 0 for different person.
    """
    rng = np.random.default_rng(random_seed)
    pairs_A, pairs_B, pair_labels = [], [], []

    unique_classes = np.unique(labels)

    for cls in tqdm(unique_classes, desc="[Pairs] Building pairs"):
        cls_idx = np.where(labels == cls)[0]

        # ---- Positive pairs ----
        if len(cls_idx) >= 2:
            n_pos = min(pairs_per_class, len(cls_idx) * (len(cls_idx) - 1) // 2)
            chosen = set()
            attempts = 0
            while len(chosen) < n_pos and attempts < n_pos * 10:
                i, j = rng.choice(cls_idx, size=2, replace=False)
                if (i, j) not in chosen and (j, i) not in chosen:
                    chosen.add((i, j))
                attempts += 1
            for (i, j) in chosen:
                pairs_A.append(images[i])
                pairs_B.append(images[j])
                pair_labels.append(1)

        # ---- Negative pairs ----
        other_classes = [c for c in unique_classes if c != cls]
        for _ in range(pairs_per_class):
            neg_cls = rng.choice(other_classes)
            neg_idx = np.where(labels == neg_cls)[0]
            i = rng.choice(cls_idx)
            j = rng.choice(neg_idx)
            pairs_A.append(images[i])
            pairs_B.append(images[j])
            pair_labels.append(0)

    pairs_A  = np.array(pairs_A,  dtype=np.float32)
    pairs_B  = np.array(pairs_B,  dtype=np.float32)
    pair_labels = np.array(pair_labels, dtype=np.float32)

    # Shuffle
    idx = rng.permutation(len(pair_labels))
    return pairs_A[idx], pairs_B[idx], pair_labels[idx]


def load_lfw_pairs_sklearn(
    subset: str = "train",
    target_hw: tuple = config.RESIZED_IMAGE_SIZE,
    color_mode: str  = config.COLOR_MODE,
):
    """
    Optionally load the official LFW pairs benchmark (train/test).
    subset: 'train' | 'test'
    """
    print(f"[Data] Fetching official LFW pairs ({subset}) …")
    color = (color_mode == "rgb")
    lfw_p = fetch_lfw_pairs(
        subset=subset,
        resize=0.5,
        color=color,
        data_home=config.DATA_DIR,
    )
    pairs  = lfw_p.pairs   # (N, 2, H, W) or (N, 2, H, W, 3)
    labels = lfw_p.target  # 1 = same, 0 = different

    A = _resize_images(pairs[:, 0], target_hw)
    B = _resize_images(pairs[:, 1], target_hw)

    A = _normalise(_add_channel_dim(A))
    B = _normalise(_add_channel_dim(B))

    print(f"[Data] Official pairs ({subset}): {len(labels)} pairs")
    return A, B, labels.astype(np.float32)


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    (Xtr, ytr), (Xv, yv), (Xte, yte), le, names = load_lfw_classification()
    print("Classes:", names[:5])
    print("Image shape:", Xtr[0].shape)

    A, B, lbl = make_pairs(Xtr, ytr, pairs_per_class=3)
    print(f"Pairs → A:{A.shape}  B:{B.shape}  labels:{lbl.shape}")
    print(f"Positive ratio: {lbl.mean():.2%}")
