import argparse
from train import main as train_main
from evaluate import evaluate_model
from predict import predict_image


def build_parser():
    parser = argparse.ArgumentParser(
        description='CIFAR-10 end-to-end CNN image classification project'
    )
    subparsers = parser.add_subparsers(dest='command', required=True)

    train_parser = subparsers.add_parser('train', help='Train the CIFAR-10 CNN model')
    train_parser.add_argument('--epochs', type=int, default=25, help='Number of training epochs')
    train_parser.add_argument('--batch-size', type=int, default=64, help='Batch size for training')
    train_parser.add_argument('--model-path', type=str, default='models/cifar10_cnn.h5', help='Path to save the trained model')

    eval_parser = subparsers.add_parser('evaluate', help='Evaluate the trained model on CIFAR-10 test data')
    eval_parser.add_argument('--model-path', type=str, default='models/cifar10_cnn.h5', help='Path to the saved model')

    predict_parser = subparsers.add_parser('predict', help='Run inference on an image using the saved model')
    predict_parser.add_argument('--model-path', type=str, default='models/cifar10_cnn.h5', help='Path to the saved model')
    predict_parser.add_argument('--image-path', type=str, help='Path to a local image file to classify')

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == 'train':
        train_main(epochs=args.epochs, batch_size=args.batch_size, model_path=args.model_path)
    elif args.command == 'evaluate':
        evaluate_model(model_path=args.model_path)
    elif args.command == 'predict':
        predict_image(model_path=args.model_path, image_path=args.image_path)


if __name__ == '__main__':
    main()
