import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from model import build_cifar10_cnn

CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def load_cifar10_data():
    (_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y_test = y_test.flatten()
    x_test = x_test.astype('float32') / 255.0
    return x_test, y_test


def evaluate_model(model_path='models/cifar10_cnn.h5'):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f'Model not found at {model_path}. Train the model first with `python app.py train`.'
        )

    x_test, y_test = load_cifar10_data()
    model = tf.keras.models.load_model(model_path)

    print(f'Loading model from {model_path} and evaluating on CIFAR-10 test data...')
    loss, accuracy = model.evaluate(x_test, y_test, verbose=2)
    print(f'Test loss: {loss:.4f}, Test accuracy: {accuracy:.4f}')

    predictions = np.argmax(model.predict(x_test, verbose=2), axis=-1)
    print('\nClassification report:')
    print(classification_report(y_test, predictions, target_names=CLASS_NAMES, digits=4))
    print('Confusion matrix shape:', confusion_matrix(y_test, predictions).shape)
    return accuracy


if __name__ == '__main__':
    evaluate_model()
