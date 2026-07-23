# =============================================================================
# model.py  –  CNN Embedding Network + Siamese head + Classifier head
# =============================================================================

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

import config


# ---------------------------------------------------------------------------
# 1.  Shared CNN Embedding Backbone
# ---------------------------------------------------------------------------

def build_embedding_network(
    input_shape: tuple = (
        config.RESIZED_IMAGE_SIZE[0],
        config.RESIZED_IMAGE_SIZE[1],
        config.N_CHANNELS,
    ),
    embedding_dim: int  = config.EMBEDDING_DIM,
    dropout_rate: float = config.DROPOUT_RATE,
    l2_reg: float       = config.L2_REG,
) -> keras.Model:
    """
    A lightweight CNN that maps a face image to a 128-D L2-normalised
    embedding vector.

    Architecture overview
    ─────────────────────
    Conv block 1  : 32 filters, 3×3, BN, ReLU, MaxPool
    Conv block 2  : 64 filters, 3×3, BN, ReLU, MaxPool
    Conv block 3  : 128 filters, 3×3, BN, ReLU, MaxPool
    Conv block 4  : 256 filters, 3×3, BN, ReLU, GlobalAvgPool
    Dense         : 512 → Dropout → embedding_dim → L2-normalise
    """
    reg = regularizers.l2(l2_reg)

    inp = keras.Input(shape=input_shape, name="face_input")

    # ── Block 1 ──────────────────────────────────────────────────
    x = layers.Conv2D(32, 3, padding="same", kernel_regularizer=reg,
                      name="conv1_1")(inp)
    x = layers.BatchNormalization(name="bn1_1")(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, 3, padding="same", kernel_regularizer=reg,
                      name="conv1_2")(x)
    x = layers.BatchNormalization(name="bn1_2")(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2, name="pool1")(x)
    x = layers.Dropout(dropout_rate / 2)(x)

    # ── Block 2 ──────────────────────────────────────────────────
    x = layers.Conv2D(64, 3, padding="same", kernel_regularizer=reg,
                      name="conv2_1")(x)
    x = layers.BatchNormalization(name="bn2_1")(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, 3, padding="same", kernel_regularizer=reg,
                      name="conv2_2")(x)
    x = layers.BatchNormalization(name="bn2_2")(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2, name="pool2")(x)
    x = layers.Dropout(dropout_rate / 2)(x)

    # ── Block 3 ──────────────────────────────────────────────────
    x = layers.Conv2D(128, 3, padding="same", kernel_regularizer=reg,
                      name="conv3_1")(x)
    x = layers.BatchNormalization(name="bn3_1")(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, 3, padding="same", kernel_regularizer=reg,
                      name="conv3_2")(x)
    x = layers.BatchNormalization(name="bn3_2")(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2, name="pool3")(x)
    x = layers.Dropout(dropout_rate / 2)(x)

    # ── Block 4 ──────────────────────────────────────────────────
    x = layers.Conv2D(256, 3, padding="same", kernel_regularizer=reg,
                      name="conv4_1")(x)
    x = layers.BatchNormalization(name="bn4_1")(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    # ── Dense head ───────────────────────────────────────────────
    x = layers.Dense(512, kernel_regularizer=reg, name="dense1")(x)
    x = layers.BatchNormalization(name="bn_dense")(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.Dense(embedding_dim, kernel_regularizer=reg,
                     name="embedding_pre_norm")(x)
    # L2-normalise so cosine similarity == dot product
    embedding = layers.Lambda(
        lambda t: tf.math.l2_normalize(t, axis=1),
        name="embedding",
    )(x)

    return keras.Model(inputs=inp, outputs=embedding, name="EmbeddingCNN")


# ---------------------------------------------------------------------------
# 2.  Siamese Network (face verification)
# ---------------------------------------------------------------------------

class EuclideanDistance(layers.Layer):
    """Computes ||a - b||_2 between two embedding vectors."""

    def call(self, inputs):
        a, b = inputs
        return tf.norm(a - b, axis=1, keepdims=True)


def build_siamese_network(
    embedding_model: keras.Model,
) -> keras.Model:
    """
    Takes two face images and outputs a similarity score in [0, 1].
    Score close to 1  → same person.
    Score close to 0  → different persons.

    Loss: binary cross-entropy on the similarity score.
    """
    input_shape = embedding_model.input_shape[1:]  # exclude batch dim

    input_a = keras.Input(shape=input_shape, name="input_A")
    input_b = keras.Input(shape=input_shape, name="input_B")

    emb_a = embedding_model(input_a)
    emb_b = embedding_model(input_b)

    # Distance
    dist = EuclideanDistance(name="euclidean_dist")([emb_a, emb_b])

    # Convert distance to similarity: sigmoid of negative distance
    similarity = layers.Dense(1, activation="sigmoid",
                               name="similarity")(dist)

    model = keras.Model(
        inputs=[input_a, input_b],
        outputs=similarity,
        name="SiameseNetwork",
    )
    return model


# ---------------------------------------------------------------------------
# 3.  Softmax Classifier (face identification)
# ---------------------------------------------------------------------------

def build_classifier(
    embedding_model: keras.Model,
    num_classes: int,
    dropout_rate: float = config.DROPOUT_RATE,
    l2_reg: float       = config.L2_REG,
) -> keras.Model:
    """
    Attaches a softmax classifier on top of the frozen embedding model
    for closed-set identification.
    """
    reg = regularizers.l2(l2_reg)
    inp = keras.Input(shape=embedding_model.input_shape[1:],
                      name="classifier_input")
    emb = embedding_model(inp)

    x = layers.Dense(256, activation="relu", kernel_regularizer=reg,
                     name="cls_dense1")(emb)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(num_classes, activation="softmax",
                     name="cls_output")(x)

    return keras.Model(inputs=inp, outputs=x, name="FaceClassifier")


# ---------------------------------------------------------------------------
# 4.  Contrastive Loss (alternative Siamese training objective)
# ---------------------------------------------------------------------------

class ContrastiveLoss(keras.losses.Loss):
    """
    Contrastive loss: pulls same-person embeddings together and pushes
    different-person embeddings apart beyond a margin.

    loss = y * d^2 + (1-y) * max(margin - d, 0)^2
    where d = Euclidean distance, y = 1 (same) / 0 (different)
    """

    def __init__(self, margin: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.margin = margin

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        sq_pred = tf.square(y_pred)
        sq_margin = tf.square(tf.maximum(self.margin - y_pred, 0))
        loss = tf.reduce_mean(y_true * sq_pred + (1 - y_true) * sq_margin)
        return loss

    def get_config(self):
        cfg = super().get_config()
        cfg["margin"] = self.margin
        return cfg


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    emb = build_embedding_network()
    emb.summary()

    siam = build_siamese_network(emb)
    siam.summary()

    cls = build_classifier(emb, num_classes=62)
    cls.summary()
