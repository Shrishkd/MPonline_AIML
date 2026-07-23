import os
import numpy as np
import tensorflow as tf
from PIL import Image

CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def preprocess_image(image_path):
    image = Image.open(image_path).convert('RGB')
    image = image.resize((32, 32))
    image_array = np.asarray(image, dtype='float32') / 255.0
    return np.expand_dims(image_array, axis=0)


def predict_image(model_path='models/cifar10_cnn.h5', image_path=None):
    if image_path is None:
        raise ValueError('Please provide --image-path to classify an image.')
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f'Model not found at {model_path}. Train first with `python app.py train`.'
        )
    if not os.path.exists(image_path):
        raise FileNotFoundError(f'Image not found at {image_path}.')

    model = tf.keras.models.load_model(model_path)
    image = preprocess_image(image_path)
    prediction = model.predict(image, verbose=0)
    class_id = int(np.argmax(prediction, axis=-1)[0])
    confidence = float(np.max(prediction))
    print(f'Predicted label: {CLASS_NAMES[class_id]} (id={class_id})')
    print(f'Confidence: {confidence:.4f}')
    return class_id, confidence


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Predict CIFAR-10 label for an image.')
    parser.add_argument('--model-path', type=str, default='models/cifar10_cnn.h5', help='Path to the saved model')
    parser.add_argument('--image-path', type=str, required=True, help='Path to the input image')
    args = parser.parse_args()

    predict_image(model_path=args.model_path, image_path=args.image_path)
