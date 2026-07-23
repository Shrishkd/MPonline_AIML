import argparse
import os
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from model import build_cifar10_cnn

CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def load_cifar10_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y_train = y_train.flatten()
    y_test = y_test.flatten()

    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    return x_train, y_train, x_test, y_test


def prepare_callbacks(model_path):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    return [
        EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6, verbose=1),
        ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True, verbose=1),
    ]


def train_model(epochs=25, batch_size=64, model_path='models/cifar10_cnn.h5'):
    x_train, y_train, x_test, y_test = load_cifar10_data()
    x_train, x_val, y_train, y_val = train_test_split(
        x_train,
        y_train,
        test_size=0.125,
        random_state=42,
        stratify=y_train,
    )

    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode='reflect',
    )
    datagen.fit(x_train)

    model = build_cifar10_cnn(input_shape=x_train.shape[1:])
    callbacks = prepare_callbacks(model_path)

    print(f'Training model for {epochs} epochs with batch size {batch_size}...')
    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=batch_size),
        epochs=epochs,
        validation_data=(x_val, y_val),
        steps_per_epoch=len(x_train) // batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    final_path = model_path.replace('.h5', '_final.h5')
    model.save(final_path)
    print(f'Final trained model saved to: {final_path}')
    return history


def main():
    parser = argparse.ArgumentParser(description='Train a CIFAR-10 CNN model.')
    parser.add_argument('--epochs', type=int, default=25, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=64, help='Training batch size')
    parser.add_argument('--model-path', type=str, default='models/cifar10_cnn.h5', help='Path to save the model')
    args = parser.parse_args()

    train_model(epochs=args.epochs, batch_size=args.batch_size, model_path=args.model_path)


if __name__ == '__main__':
    main()
