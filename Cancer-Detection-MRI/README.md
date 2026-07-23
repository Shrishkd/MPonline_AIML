# Cancer Detection using MRI Images

This project provides a simple pipeline for brain cancer detection using MRI images. It includes training a convolutional neural network, saving the model, and deploying a Flask web app for uploading images and getting predictions.

## Project structure

- `app.py` - Flask web application for image upload and prediction
- `train.py` - Training script for an MRI classifier using transfer learning
- `model.py` - Model building and prediction helper functions
- `requirements.txt` - Python dependencies
- `templates/index.html` - Web UI for uploading MRI images
- `static/style.css` - Styling for the web UI
- `data/` - Placeholder for MRI dataset
- `models/` - Saved model artifacts

## Setup

1. Create and activate a Python environment

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Organize your dataset

Place MRI images under `data/train/benign`, `data/train/malignant`, `data/validation/benign`, and `data/validation/malignant`.

4. Train the model

```bash
python train.py
```

5. Run the app

```bash
python app.py
```

6. Open `http://127.0.0.1:5000` in your browser.
