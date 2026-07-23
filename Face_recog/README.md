# Face Recognition using CNN — LFW Dataset

An end-to-end face recognition system built with TensorFlow/Keras on the
**Labeled Faces in the Wild (LFW)** benchmark dataset.

---

## What's Inside

| File | Purpose |
|------|---------|
| `config.py` | Central configuration (paths, hyperparameters) |
| `data_loader.py` | LFW download, preprocessing, pair generation |
| `model.py` | CNN embedding backbone, Siamese network, classifier |
| `train_siamese.py` | Train the face **verification** model |
| `train_classifier.py` | Train the face **identification** model |
| `evaluate.py` | ROC, PR curve, confusion matrix, t-SNE, EER |
| `inference.py` | Predict on new images (CLI + Python API) |
| `utils.py` | EDA plots, visualisation helpers |
| `run_pipeline.py` | Run the entire pipeline in one command |
| `face_recognition_lfw.ipynb` | Interactive Jupyter notebook walkthrough |

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python run_pipeline.py
```

This will:
1. Download the LFW dataset (first run only, ~200 MB)
2. Run EDA and save plots to `plots/`
3. Train the Siamese verification network
4. Train the softmax identification classifier
5. Evaluate both models and save all result plots
6. Run a live inference demo

### 3. Run individual stages
```bash
python run_pipeline.py --stages data          # EDA only
python run_pipeline.py --stages siamese       # train verifier
python run_pipeline.py --stages classifier    # train identifier
python run_pipeline.py --stages evaluate      # evaluation suite
python run_pipeline.py --stages demo          # inference demo
```

### 4. Jupyter notebook
```bash
jupyter notebook face_recognition_lfw.ipynb
```

---

## Architecture

### CNN Embedding Backbone

```
Input (96×96×1)
  └─ Conv Block 1: Conv2D(32) × 2 → BN → ReLU → MaxPool → Dropout
  └─ Conv Block 2: Conv2D(64) × 2 → BN → ReLU → MaxPool → Dropout
  └─ Conv Block 3: Conv2D(128) × 2 → BN → ReLU → MaxPool → Dropout
  └─ Conv Block 4: Conv2D(256) → BN → ReLU → GlobalAvgPool
  └─ Dense(512) → BN → ReLU → Dropout
  └─ Dense(128) → L2-Normalise
       ↓
  128-D face embedding vector
```

### Siamese Network (Verification)
Two images share the embedding backbone. The Euclidean distance between
embeddings is fed through a sigmoid head to produce a similarity score.
- Loss: Binary cross-entropy
- Metric: AUC, EER

### Softmax Classifier (Identification)
The embedding backbone is frozen then fine-tuned with a Dense + softmax
head over all identities.
- Loss: Categorical cross-entropy
- Metrics: Top-1, Top-5 accuracy

---

## Inference API

```python
from inference import verify, identify

# Face verification
result = verify("person_a.jpg", "person_b.jpg", threshold=0.5)
# {'similarity_score': 0.87, 'is_same_person': True, 'euclidean_distance': 0.31, ...}

# Face identification
preds = identify("query.jpg", top_k=5)
# [{'name': 'George W Bush', 'probability': 0.94}, ...]
```

### CLI
```bash
# Verify two images
python inference.py verify path/to/a.jpg path/to/b.jpg --threshold 0.5 --save result.png

# Identify a face
python inference.py identify path/to/face.jpg --top_k 5 --save result.png

# Demo on LFW test images
python inference.py demo
```

---

## Output Files

| Directory | Contents |
|-----------|---------|
| `models/` | Saved Keras models (embedding, siamese, classifier) |
| `plots/` | EDA plots, training curves, ROC, PR, confusion matrix, t-SNE |
| `logs/` | TensorBoard logs, CSV training logs |
| `data/` | LFW dataset cache + label encoder |

---

## Configuration

Edit `config.py` to adjust:
- `LFW_MIN_FACES` — minimum images per identity (default: 20)
- `RESIZED_IMAGE_SIZE` — input resolution fed to the CNN (default: 96×96)
- `EMBEDDING_DIM` — face embedding size (default: 128)
- `EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE` — training hyperparameters
- `COLOR_MODE` — `"grayscale"` or `"rgb"`

---

## Dataset

**LFW (Labeled Faces in the Wild)** — collected at UMass Amherst.
Downloaded automatically via `sklearn.datasets.fetch_lfw_people`.

- ~13,000 face images
- 5,749 unique identities
- With `min_faces=20`: ~3,000 images across ~62 identities

---

## Requirements

- Python 3.9+
- TensorFlow 2.16+
- scikit-learn 1.5+
- OpenCV, Pillow, Matplotlib, Seaborn, tqdm
