"""Single-class YOLO11 ONNX inference, with no PyTorch dependency."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / 'models' / 'plate-detector.onnx'


def letterbox(image, size=640):
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    new_width, new_height = round(width * scale), round(height * scale)
    left, top = (size - new_width) // 2, (size - new_height) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + new_height, left:left + new_width] = cv2.resize(image, (new_width, new_height))
    tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    return tensor, (new_width / width, new_height / height, left, top)


def iou(box, others):
    box, others = np.asarray(box), np.asarray(others)
    intersection = np.maximum(0, np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2])).prod(axis=1)
    union = (box[2:] - box[:2]).prod() + (others[:, 2:] - others[:, :2]).prod(axis=1) - intersection
    return intersection / np.maximum(union, 1e-9)


def decode(output, transform, shape, confidence=.25, overlap=.45):
    raw = np.asarray(output)
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != 5:
        raise ValueError('Expected single-class YOLO output [1, 5, anchors]')
    rows = raw[0].T
    rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 4] >= confidence)]
    if not len(rows):
        return []
    scale_x, scale_y, left, top = transform
    boxes = np.column_stack((rows[:, 0] - rows[:, 2] / 2, rows[:, 1] - rows[:, 3] / 2,
                             rows[:, 0] + rows[:, 2] / 2, rows[:, 1] + rows[:, 3] / 2))
    boxes = (boxes - [left, top, left, top]) / [scale_x, scale_y, scale_x, scale_y]
    height, width = shape[:2]
    boxes = np.clip(boxes, [0, 0, 0, 0], [width, height, width, height])
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, rows = boxes[valid], rows[valid]
    order = np.argsort(-rows[:, 4], kind='stable')
    selected = []
    while len(order):
        index = order[0]
        selected.append({'bbox': [int(np.floor(boxes[index, 0])), int(np.floor(boxes[index, 1])),
                                  int(np.ceil(boxes[index, 2])), int(np.ceil(boxes[index, 3]))],
                         'detection_confidence': float(rows[index, 4])})
        order = order[1:][iou(boxes[index], boxes[order[1:]]) <= overlap] if len(order) > 1 else []
    return sorted(selected, key=lambda item: (item['bbox'][1], item['bbox'][0]))


class PlateDetector:
    def __init__(self, model_path):
        if not Path(model_path).is_file():
            raise FileNotFoundError('Plate model missing; run scripts/download_detector.py')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=['CPUExecutionProvider'])
        inputs = self.session.get_inputs()
        expected = [1, 3, 640, 640]
        if (len(inputs) != 1 or len(inputs[0].shape) != 4 or
                any(isinstance(value, int) and value != target for value, target in zip(inputs[0].shape, expected)) or
                inputs[0].type != 'tensor(float)'):
            raise ValueError('Expected float32 YOLO input [1,3,640,640]')
        self.input_name = inputs[0].name

    def detect(self, image, confidence=.25):
        tensor, transform = letterbox(image)
        output = self.session.run(None, {self.input_name: tensor})[0]
        return decode(output, transform, image.shape, confidence=confidence)


@lru_cache(maxsize=1)
def get_detector(model_path):
    return PlateDetector(model_path)
