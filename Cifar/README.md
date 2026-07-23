# CIFAR-10 Image Classification with CNN

This project provides an end-to-end CIFAR-10 image classification pipeline using TensorFlow/Keras.

## Files

- `app.py`: CLI entry point with `train`, `evaluate`, and `predict` commands
- `model.py`: CNN model architecture and compilation
- `train.py`: training pipeline with data augmentation and callbacks
- `evaluate.py`: model evaluation on the CIFAR-10 test dataset
- `predict.py`: image preprocessing and inference for a local image file
- `requirements.txt`: Python package dependencies

## Setup

Install dependencies in a Python environment:

```bash
python -m pip install -r requirements.txt
```

## Train

```bash
python app.py train --epochs 25 --batch-size 64 --model-path models/cifar10_cnn.h5
```

## Evaluate

```bash
python app.py evaluate --model-path models/cifar10_cnn.h5
```

## Predict

```bash
python app.py predict --model-path models/cifar10_cnn.h5 --image-path path/to/image.jpg
```

## Notes

- The CIFAR-10 dataset is loaded automatically from TensorFlow Datasets.
- The model includes data augmentation, batch normalization, and dropout for robustness.
- The project saves the best validation model and also a final trained model file.
