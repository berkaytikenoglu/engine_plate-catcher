import re
from functools import lru_cache

import cv2
import numpy as np

# A letter may precede the plate: the OCR reads the blue TR band as junk letters (e.g. "L06AGF353").
PLATE_PATTERN = re.compile(r'(?<!\d)(\d{2})([A-Z]{1,3})(\d{2,5})(?![A-Z0-9])')
FULL_PATTERN = re.compile(r'([0-9]{2}) ([A-Z]{1,3}) ([0-9]{2,5})')


def is_valid_plate(text):
    match = FULL_PATTERN.fullmatch(text or '')
    # Five digits only with a single letter (e.g. 34 A 55164)
    return bool(match) and 1 <= int(match.group(1)) <= 81 and (len(match.group(3)) <= 4 or len(match.group(2)) == 1)


def parse_plate(text):
    compact = re.sub(r'[^A-Z0-9]', '', (text or '').upper())
    if compact.startswith('TR'):
        compact = compact[2:]
    for match in PLATE_PATTERN.finditer(compact):
        plate = f'{match.group(1)} {match.group(2)} {match.group(3)}'
        if is_valid_plate(plate):
            return plate
    return None


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def load_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot read image")
    return image


def find_plate_region(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.bilateralFilter(gray, 11, 17, 17), 30, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    height, width = image.shape[:2]
    best, best_area = None, 0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if h and 2 <= w / h <= 6 and area > best_area and area >= 0.02 * height * width:
            best, best_area = (x, y, w, h), area
    if best is None:
        return image
    x, y, w, h = best
    return image[y:y + h, x:x + w]


def ocr_text(image):
    result, _ = _engine()(image)
    if not result:
        return ''
    return ' '.join(str(item[1]) for item in result)


def read_plate(path):
    return read_plate_image(load_image(path))


def read_plate_image(image):
    region = find_plate_region(image)
    for candidate in (region, image):
        plate = parse_plate(ocr_text(candidate))
        if plate:
            return plate
    raise ValueError("Plate text not recognized")


def read_plates_image(image, padding=10):
    """Return all recognized plate text regions and padded crops in source pixels."""
    result, _ = _engine()(image)
    regions = []
    for points, text, confidence in result or []:
        points = np.asarray(points)
        x1, y1 = np.floor(points.min(axis=0)).astype(int)
        x2, y2 = np.ceil(points.max(axis=0)).astype(int)
        regions.append((int(x1), int(y1), int(x2), int(y2), text, float(confidence)))

    candidates = []
    for region in regions:
        # A plate may be recognized as one line or as separate adjacent words.
        row = sorted((other for other in regions
                      if abs((other[1] + other[3]) - (region[1] + region[3])) / 2
                      <= .5 * min(other[3] - other[1], region[3] - region[1])
                      and other[0] >= region[0]), key=lambda item: item[0])
        group = []
        for other in row[:3]:
            if group and other[0] - group[-1][2] > 1.5 * max(other[3] - other[1], group[-1][3] - group[-1][1]):
                break
            group.append(other)
            plate = parse_plate(' '.join(item[4] for item in group))
            if plate:
                candidates.append({
                    'plate': plate,
                    'bbox': [min(item[0] for item in group), min(item[1] for item in group),
                             max(item[2] for item in group), max(item[3] for item in group)],
                    'confidence': min(item[5] for item in group),
                })
                break

    found = []
    height, width = image.shape[:2]
    for item in sorted(candidates, key=lambda item: (item['bbox'][1], item['bbox'][0])):
        x1, y1, x2, y2 = item['bbox']
        if any(item['plate'] == old['plate'] and
               min(x2, old['bbox'][2]) > max(x1, old['bbox'][0]) and
               min(y2, old['bbox'][3]) > max(y1, old['bbox'][1]) for old in found):
            continue
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        item['bbox'] = [x1, y1, x2, y2]
        crop_box = [max(0, x1 - padding), max(0, y1 - padding),
                    min(width, x2 + padding), min(height, y2 + padding)]
        left, top, right, bottom = crop_box
        item['crop_bbox'] = crop_box
        item['crop'] = image[top:bottom, left:right].copy()
        found.append(item)
    return found
