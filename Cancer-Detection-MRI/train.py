import os
import argparse
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from model import build_model, get_data_generators


def parse_args():
    parser = argparse.ArgumentParser(description='Train MRI cancer detection model')
    parser.add_argument('--train_dir', type=str, default='data/train', help='Path to training images')
    parser.add_argument('--val_dir', type=str, default='data/validation', help='Path to validation images')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--model_dir', type=str, default='models', help='Output model directory')
    return parser.parse_args()


def train():
    args = parse_args()
    train_generator, validation_generator = get_data_generators(
        args.train_dir,
        args.val_dir,
        target_size=(224, 224),
        batch_size=args.batch_size
    )

    model = build_model(input_shape=(224, 224, 3), classes=len(train_generator.class_indices))

    os.makedirs(args.model_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.model_dir, 'best_model.h5')

    callbacks = [
        ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, verbose=1),
        EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1)
    ]

    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // args.batch_size,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // args.batch_size,
        epochs=args.epochs,
        callbacks=callbacks
    )

    class_indices_path = os.path.join(args.model_dir, 'class_indices.json')
    with open(class_indices_path, 'w') as f:
        import json

        json.dump(train_generator.class_indices, f)

    model.save(os.path.join(args.model_dir, 'final_model.h5'))
    print('Training complete. Models saved to', args.model_dir)


if __name__ == '__main__':
    train()
