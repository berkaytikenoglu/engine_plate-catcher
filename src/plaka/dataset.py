"""JSON: [{"image":"relative.png","bbox":[x1,y1,x2,y2],"text":"34ABC123"}].
Boxes use pixels, exclusive right/bottom edges. One labeled plate per image.
Text uses 1–12 uppercase ASCII letters/digits. Paths resolve beside JSON.
"""
import json
from pathlib import Path

import cv2
import numpy as np

ALPHABET = "_0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MAX_TEXT = 12


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def features(image):
    if image is None or image.size == 0:
        raise ValueError("Empty image")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (32, 16)).astype(np.float64).reshape(-1) / 255


def load_dataset(path):
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Dataset must be a nonempty JSON array")
    result = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("image"), str):
            raise ValueError("Missing image path")
        image = read_image(path.parent / row["image"])
        box = row.get("bbox")
        text = row.get("text")
        if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError("bbox must contain four integers")
        x1, y1, x2, y2 = box
        h, w = image.shape[:2]
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError("bbox outside image")
        if not isinstance(text, str) or not 1 <= len(text) <= MAX_TEXT or any(c not in ALPHABET[1:] for c in text):
            raise ValueError("Invalid plate text")
        result.append((image, np.array(box, dtype=float) / [w, h, w, h], text))
    return result
