"""Plate detection and crop recognition are separate operations."""
import os

from .detector import DEFAULT_MODEL, get_detector
from .ocr import _engine, parse_plate


def detector():
    return get_detector(os.environ.get('PLAKA_DETECTOR_MODEL', str(DEFAULT_MODEL)))


def read_detected_plates(image, padding=10):
    model = detector()
    height, width = image.shape[:2]
    found = []
    for detection in model.detect(image):
        x1, y1, x2, y2 = detection['bbox']
        # Recognition sees the detected plate; the response crop adds padding separately.
        result, _ = _engine()(image[y1:y2, x1:x2], use_det=False, use_cls=False)
        raw_text = ' '.join(str(item[0]) for item in result or [])
        plate = parse_plate(raw_text)
        confidence = min((float(item[1]) for item in result or []), default=0.)
        crop_box = [max(0, x1 - padding), max(0, y1 - padding), min(width, x2 + padding), min(height, y2 + padding)]
        left, top, right, bottom = crop_box
        found.append({**detection, 'plate': plate, 'raw_text': raw_text,
                      'confidence': confidence, 'recognition_confidence': confidence,
                      'status': 'recognized' if plate else 'unreadable', 'crop_bbox': crop_box,
                      'crop': image[top:bottom, left:right].copy()})
    return found
