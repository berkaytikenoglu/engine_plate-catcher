"""Plate detection and crop recognition are separate operations."""
import os

import cv2

from .detector import DEFAULT_MODEL, get_detector
from .ocr import _engine, parse_plate


def detector():
    return get_detector(os.environ.get('PLAKA_DETECTOR_MODEL', str(DEFAULT_MODEL)))


def _line(crop):
    result, _ = _engine()(crop, use_det=False, use_cls=False)
    return ' '.join(str(item[0]) for item in result or []), min((float(item[1]) for item in result or []), default=0.)


def _fit(crop, side=640):
    """Text detection memory grows with the image: a plate filling a 1920 px photo ran out of 512 MB."""
    scale = side / max(crop.shape[:2])
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else crop


def _lines(crop):
    """Text detection on: finds each line, read top to bottom (two-line plates, crops with margins)."""
    result, _ = _engine()(_fit(crop), use_det=True, use_cls=False)
    # The blue band's "TR" is read as its own line; it is not part of the plate
    items = sorted((r for r in result or [] if len(r) == 3 and str(r[1]).strip().upper() != 'TR'), key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])))
    # Top lines first, one more at a time: the dealer text under the plate must not glue onto it
    texts = [str(item[1]) for item in items]
    return [' '.join(texts[:n]) for n in range(1, len(texts) + 1)] or [''], min((float(item[2]) for item in items), default=0.)


def _upscale(crop, height):
    scale = height / max(crop.shape[0], 1)
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1 else crop


def _halves(crop):
    """Two-line plate: top and bottom half read separately."""
    middle = crop.shape[0] // 2
    top, bottom = _line(_upscale(crop[:middle], 96)), _line(_upscale(crop[middle:], 96))
    return f'{top[0]} {bottom[0]}', min(top[1], bottom[1])


def read_crop(image, bbox):
    """Reads one detected plate; tries cheaper readings first. Returns (plate | None, raw text, confidence).

    Measured on 20 real photos (Wikimedia Commons, deneme/): single reading 10/20, these steps 16/20.
    """
    x1, y1, x2, y2 = bbox
    crop = image[y1:y2, x1:x2]
    margin = image[max(0, y1 - 10):y2 + 10, max(0, x1 - 10):x2 + 10]
    height, width = crop.shape[:2]
    attempts = [lambda: _line(crop), lambda: _lines(margin), lambda: _line(_upscale(crop, 96)), lambda: _lines(_upscale(margin, 160))]
    if height and width / height < 2.6:  # square-ish: two-line plate, read each half
        attempts.append(lambda: _halves(crop))
    first = None
    for attempt in attempts:
        texts, confidence = attempt()
        for text in [texts] if isinstance(texts, str) else texts:
            first = first or (text, confidence)
            plate = parse_plate(text)
            if plate:
                return plate, text, confidence
    return None, first[0], first[1]


def read_detected_plates(image, padding=10):
    model = detector()
    height, width = image.shape[:2]
    found = []
    for detection in model.detect(image):
        x1, y1, x2, y2 = detection['bbox']
        # Recognition sees the detected plate; the response crop adds padding separately.
        plate, raw_text, confidence = read_crop(image, detection['bbox'])
        crop_box = [max(0, x1 - padding), max(0, y1 - padding), min(width, x2 + padding), min(height, y2 + padding)]
        left, top, right, bottom = crop_box
        found.append({**detection, 'plate': plate, 'raw_text': raw_text,
                      'confidence': confidence, 'recognition_confidence': confidence,
                      'status': 'recognized' if plate else 'unreadable', 'crop_bbox': crop_box,
                      'crop': image[top:bottom, left:right].copy()})
    return found
