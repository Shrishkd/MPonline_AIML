# =============================================================================
# train_siamese.py  –  Train the Siamese verification network on LFW pairs
# =============================================================================

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split

import config
from data_loader import load_lfw_classification, make_pairs
from model import build_embedding_network, build_siamese_network, ContrastiveLoss


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
tf.random.set_seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)


# ---------------------------------------------------------------------------
# 1.  Data
# ---------------------------------------------------------------------------
print("=" * 60)
print("  LFW FACE VERIFICATION — SIAMESE NETWORK TRAINING")
print("=" * 60)

(X_train, y_train), (X_val, y_val), (X_test, y_test), le, names = \
    load_lfw_classification()

# Build pairs from training set
print("\n[Train] Building training pairs …")
A_train, B_train, lbl_train = make_pairs(
    X_train, y_train, pairs_per_class=config.PAIRS_PER_CLASS
)

print("[Train] Building validation pairs …")
A_val, B_val, lbl_val = make_pairs(
    X_val, y_val, pairs_per_class=config.PAIRS_PER_CLASS
)

print("[Train] Building test pairs …")
A_test, B_test, lbl_test = make_pairs(
    X_test, y_test, pairs_per_class=config.PAIRS_PER_CLASS
)

print(f"\nTrain pairs : {len(lbl_train)}  "
      f"(pos={lbl_train.sum():.0f}  neg={(1-lbl_train).sum():.0f})")
print(f"Val   pairs : {len(lbl_val)}")
print(f"Test  pairs : {len(lbl_test)}")


# ---------------------------------------------------------------------------
# 2.  Model
# ---------------------------------------------------------------------------
print("\n[Model] Building Siamese network …")
embedding_model = build_embedding_network()
siamese_model   = build_siamese_network(embedding_model)

siamese_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=["accuracy",
             keras.metrics.AUC(name="auc"),
             keras.metrics.Precision(name="precision"),
             keras.metrics.Recall(name="recall")],
)
siamese_model.summary()


# ---------------------------------------------------------------------------
# 3.  Callbacks
# ---------------------------------------------------------------------------
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_auc",
        patience=config.EARLY_STOPPING_PATIENCE,
        mode="max",
        restore_best_weights=True,
        verbose=1,
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=config.LR_REDUCE_FACTOR,
        patience=config.LR_REDUCE_PATIENCE,
        min_lr=config.LR_MIN,
        verbose=1,
    ),
    keras.callbacks.ModelCheckpoint(
        filepath=config.SIAMESE_MODEL_PATH,
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1,
    ),
    keras.callbacks.TensorBoard(
        log_dir=os.path.join(config.LOG_DIR, "siamese"),
        histogram_freq=1,
    ),
    keras.callbacks.CSVLogger(
        os.path.join(config.LOG_DIR, "siamese_training.csv"),
        append=False,
    ),
]


# ---------------------------------------------------------------------------
# 4.  Train
# ---------------------------------------------------------------------------
print("\n[Train] Starting training …")
history = siamese_model.fit(
    x=[A_train, B_train],
    y=lbl_train,
    validation_data=([A_val, B_val], lbl_val),
    batch_size=config.BATCH_SIZE,
    epochs=config.EPOCHS,
    callbacks=callbacks,
    verbose=1,
)


# ---------------------------------------------------------------------------
# 5.  Save embedding model separately (used at inference time)
# ---------------------------------------------------------------------------
embedding_model.save(config.EMBEDDING_MODEL_PATH)
print(f"\n[Save] Embedding model saved → {config.EMBEDDING_MODEL_PATH}")
print(f"[Save] Siamese model saved   → {config.SIAMESE_MODEL_PATH}")


# ---------------------------------------------------------------------------
# 6.  Training curves
# ---------------------------------------------------------------------------
def _plot_metric(history, metric: str, title: str, path: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.history[metric],       label="Train", linewidth=2)
    ax.plot(history.history[f"val_{metric}"], label="Val", linewidth=2)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.capitalize())
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved → {path}")


_plot_metric(history, "loss",     "Siamese – Loss",
             os.path.join(config.PLOT_DIR, "siam_loss.png"))
_plot_metric(history, "accuracy", "Siamese – Accuracy",
             os.path.join(config.PLOT_DIR, "siam_accuracy.png"))
_plot_metric(history, "auc",      "Siamese – AUC",
             os.path.join(config.PLOT_DIR, "siam_auc.png"))


# ---------------------------------------------------------------------------
# 7.  Test evaluation
# ---------------------------------------------------------------------------
print("\n[Eval] Evaluating on test pairs …")
results = siamese_model.evaluate(
    [A_test, B_test], lbl_test,
    batch_size=config.BATCH_SIZE,
    verbose=1,
)
metric_names = siamese_model.metrics_names
for name, val in zip(metric_names, results):
    print(f"  {name:15s}: {val:.4f}")
