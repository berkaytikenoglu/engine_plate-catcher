import argparse
from pathlib import Path

import cv2

from .ocr import is_valid_plate, load_image, parse_plate, read_plate

EXAMPLES = Path(__file__).resolve().parents[2] / 'examples'


def selfcheck():
    if parse_plate('TR 34-abc 123') != '34 ABC 123' or parse_plate('99 ABC 123') is not None:
        raise ValueError("Plate normalization check failed")
    if not is_valid_plate('34 ABC 123') or is_valid_plate('34 ABCD 123'):
        raise ValueError("Plate format check failed")
    # Only the bundled samples: a photo the user drops into examples/ must not break the self-check.
    examples = sorted(EXAMPLES.glob('plate_*.jpg'))
    if not examples:
        raise ValueError("No example images found")
    for path in examples:
        plate = read_plate(path)
        if not is_valid_plate(plate):
            raise ValueError(f"Invalid plate read from {path.name}")
    print(f'Selfcheck passed on {len(examples)} example image(s); real-world accuracy not measured.')


def main():
    parser = argparse.ArgumentParser(description='Turkish plate reader (OpenCV + RapidOCR); real-world accuracy unmeasured.')
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train')
    train.add_argument('dataset')
    train.add_argument('model')
    train.add_argument('--epochs', type=int, default=100)
    train.add_argument('--rate', type=float, default=.05)
    for kind in ('image', 'video', 'camera'):
        command = commands.add_parser(kind)
        command.add_argument('model')
        command.add_argument('source', type=int if kind == 'camera' else str)
        command.add_argument('output')
        if kind == 'camera':
            command.add_argument('--limit', type=int, default=300)
    read_command = commands.add_parser('read')
    read_command.add_argument('source')
    commands.add_parser('selfcheck')
    args = parser.parse_args()
    try:
        if args.command == 'selfcheck':
            selfcheck()
        elif args.command == 'read':
            # Same YOLO path as the HTTP API; the legacy reader covers plate-only images YOLO may skip.
            from .pipeline import read_detected_plates
            plates = [item['plate'] for item in read_detected_plates(load_image(args.source)) if item['plate']]
            print('\n'.join(plates) if plates else read_plate(args.source))
        elif args.command == 'train':
            from .dataset import load_dataset
            from .models import Model
            model = Model()
            model.train(load_dataset(args.dataset), args.epochs, args.rate)
            model.save(args.model)
        else:
            from .media import process
            from .models import Model
            process(Model.load(args.model), args.command, args.source, args.output, getattr(args, 'limit', 300))
    except (OSError, ValueError, KeyError, cv2.error) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
