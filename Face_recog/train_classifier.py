# =============================================================================
# train_classifier.py  –  Fine-tune a softmax classifier on LFW identities
# =============================================================================

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

import config
from data_loader import load_lfw_classification
from model import build_embedding_network, build_classifier


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
tf.random.set_seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)

print("=" * 60)
print("  LFW FACE IDENTIFICATION — CLASSIFIER TRAINING")
print("=" * 60)


# ---------------------------------------------------------------------------
# 1.  Data
# ---------------------------------------------------------------------------
(X_train, y_train), (X_val, y_val), (X_test, y_test), le, class_names = \
    load_lfw_classification()

num_classes = len(class_names)
print(f"\n[Data] Number of identities: {num_classes}")

# One-hot encode
y_train_oh = keras.utils.to_categorical(y_train, num_classes)
y_val_oh   = keras.utils.to_categorical(y_val,   num_classes)
y_test_oh  = keras.utils.to_categorical(y_test,  num_classes)


# ---------------------------------------------------------------------------
# 2.  Data Augmentation
# ---------------------------------------------------------------------------

def augment_fn(image):
    """Apply on-the-fly augmentation to a single image tensor."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.15)
    image = tf.image.random_contrast(image, lower=0.85, upper=1.15)
    return image


train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train_oh))
train_ds = (train_ds
            .shuffle(len(X_train), seed=config.RANDOM_SEED)
            .map(lambda x, y: (augment_fn(x), y),
                 num_parallel_calls=tf.data.AUTOTUNE)
            .batch(config.BATCH_SIZE)
            .prefetch(tf.data.AUTOTUNE))

val_ds = (tf.data.Dataset.from_tensor_slices((X_val, y_val_oh))
          .batch(config.BATCH_SIZE)
          .prefetch(tf.data.AUTOTUNE))

test_ds = (tf.data.Dataset.from_tensor_slices((X_test, y_test_oh))
           .batch(config.BATCH_SIZE)
           .prefetch(tf.data.AUTOTUNE))


# ---------------------------------------------------------------------------
# 3.  Phase 1 – Train classifier head with frozen backbone
# ---------------------------------------------------------------------------
print("\n[Phase 1] Training classifier head (backbone frozen) …")

embedding_model = build_embedding_network()
embedding_model.trainable = False

classifier = build_classifier(embedding_model, num_classes)

classifier.compile(
    optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
    loss="categorical_crossentropy",
    metrics=["accuracy",
             keras.metrics.TopKCategoricalAccuracy(k=5, name="top5_acc")],
)
classifier.summary()

callbacks_phase1 = [
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=config.EARLY_STOPPING_PATIENCE,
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
        filepath=config.CLASSIFIER_MODEL_PATH.replace(".keras", "_phase1.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
    keras.callbacks.CSVLogger(
        os.path.join(config.LOG_DIR, "classifier_phase1.csv")
    ),
]

hist1 = classifier.fit(
    train_ds,
    validation_data=val_ds,
    epochs=config.EPOCHS,
    callbacks=callbacks_phase1,
)


# ---------------------------------------------------------------------------
# 4.  Phase 2 – Fine-tune the entire network at a lower LR
# ---------------------------------------------------------------------------
print("\n[Phase 2] Fine-tuning entire network (backbone unfrozen) …")

embedding_model.trainable = True

# Re-compile with a much lower learning rate
classifier.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=config.LEARNING_RATE / 10
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy",
             keras.metrics.TopKCategoricalAccuracy(k=5, name="top5_acc")],
)

callbacks_phase2 = [
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=config.EARLY_STOPPING_PATIENCE,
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
        filepath=config.CLASSIFIER_MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
    keras.callbacks.TensorBoard(
        log_dir=os.path.join(config.LOG_DIR, "classifier"),
        histogram_freq=1,
    ),
    keras.callbacks.CSVLogger(
        os.path.join(config.LOG_DIR, "classifier_phase2.csv")
    ),
]

hist2 = classifier.fit(
    train_ds,
    validation_data=val_ds,
    epochs=config.EPOCHS,
    callbacks=callbacks_phase2,
    initial_epoch=len(hist1.history["loss"]),
)


# ---------------------------------------------------------------------------
# 5.  Evaluation
# ---------------------------------------------------------------------------
print("\n[Eval] Evaluating classifier on test set …")
results = classifier.evaluate(test_ds, verbose=1)
for name, val in zip(classifier.metrics_names, results):
    print(f"  {name:15s}: {val:.4f}")


# ---------------------------------------------------------------------------
# 6.  Combine histories and plot
# ---------------------------------------------------------------------------
def _combine(h1, h2, key):
    return h1.history.get(key, []) + h2.history.get(key, [])


def plot_training(h1, h2):
    epochs1 = range(1, len(h1.history["loss"]) + 1)
    epochs2 = range(
        len(h1.history["loss"]) + 1,
        len(h1.history["loss"]) + len(h2.history["loss"]) + 1,
    )
    all_epochs = list(epochs1) + list(epochs2)

    for metric, title in [
        ("loss",     "Classifier – Loss"),
        ("accuracy", "Classifier – Accuracy"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        train_vals = _combine(h1, h2, metric)
        val_vals   = _combine(h1, h2, f"val_{metric}")
        ax.plot(all_epochs, train_vals, label="Train", linewidth=2)
        ax.plot(all_epochs, val_vals,   label="Val",   linewidth=2)
        ax.axvline(len(epochs1), color="gray", linestyle="--",
                   alpha=0.7, label="Unfreeze backbone")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        save_path = os.path.join(config.PLOT_DIR, f"cls_{metric}.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"[Plot] Saved → {save_path}")


plot_training(hist1, hist2)
