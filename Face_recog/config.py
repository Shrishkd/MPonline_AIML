# =============================================================================
# config.py  –  Central configuration for the LFW Face Recognition project
# =============================================================================

import os

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
PLOT_DIR   = os.path.join(BASE_DIR, "plots")
LOG_DIR    = os.path.join(BASE_DIR, "logs")

for _dir in (DATA_DIR, MODEL_DIR, PLOT_DIR, LOG_DIR):
    os.makedirs(_dir, exist_ok=True)

# ------------------------------------------------------------------
# LFW Dataset settings
# ------------------------------------------------------------------
LFW_MIN_FACES      = 20       # minimum images per person to include
IMAGE_SIZE         = (62, 47) # native LFW crop size (height, width)
RESIZED_IMAGE_SIZE = (96, 96) # resize target fed to the CNN
COLOR_MODE         = "grayscale"  # "grayscale" or "rgb"
N_CHANNELS         = 1 if COLOR_MODE == "grayscale" else 3

# ------------------------------------------------------------------
# Pair generation (for Siamese / verification task)
# ------------------------------------------------------------------
PAIRS_PER_CLASS    = 5   # positive pairs per identity
RANDOM_SEED        = 42

# ------------------------------------------------------------------
# Training hyperparameters
# ------------------------------------------------------------------
BATCH_SIZE         = 32
EPOCHS             = 50
LEARNING_RATE      = 1e-3
VALIDATION_SPLIT   = 0.15
TEST_SPLIT         = 0.15
DROPOUT_RATE       = 0.4
L2_REG             = 1e-4
EMBEDDING_DIM      = 128   # size of the face embedding vector

# ------------------------------------------------------------------
# Callbacks
# ------------------------------------------------------------------
EARLY_STOPPING_PATIENCE = 8
LR_REDUCE_PATIENCE      = 4
LR_REDUCE_FACTOR        = 0.5
LR_MIN                  = 1e-6

# ------------------------------------------------------------------
# Saved artefact names
# ------------------------------------------------------------------
EMBEDDING_MODEL_PATH = os.path.join(MODEL_DIR, "embedding_model.keras")
SIAMESE_MODEL_PATH   = os.path.join(MODEL_DIR, "siamese_model.keras")
CLASSIFIER_MODEL_PATH= os.path.join(MODEL_DIR, "classifier_model.keras")
LABEL_ENCODER_PATH   = os.path.join(DATA_DIR,  "label_encoder.pkl")
SCALER_PATH          = os.path.join(DATA_DIR,  "scaler.pkl")
