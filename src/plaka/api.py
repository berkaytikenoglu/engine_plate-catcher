"""HTTP interface for the existing plate reader."""
import base64
from threading import Lock
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from .ocr import read_plates_image
from .pipeline import read_detected_plates

app = FastAPI(title="Plaka API", version="0.1.0")
MAX_FILE_BYTES = 10 * 1024 * 1024
ocr_lock = Lock()


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/read')
def read(file: UploadFile = File(...), backend: Literal['yolo', 'legacy'] = 'yolo'):
    try:
        data = file.file.read(MAX_FILE_BYTES + 1)
    finally:
        file.file.close()
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, 'Image exceeds 10 MiB')
    if not data:
        raise HTTPException(400, 'Empty image')
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        raise HTTPException(400, 'Cannot decode image')
    # The shared OCR engine is used by one request at a time.
    try:
        with ocr_lock:
            found = (read_detected_plates if backend == 'yolo' else read_plates_image)(image, padding=10)
    except FileNotFoundError as error:
        raise HTTPException(503, str(error)) from error
    plates = []
    for item in found:
        ok, encoded = cv2.imencode('.png', item.pop('crop'))
        if not ok:
            raise HTTPException(500, 'Cannot encode plate crop')
        item['image'] = 'data:image/png;base64,' + base64.b64encode(encoded).decode('ascii')
        plates.append(item)
    recognized = [item for item in plates if item['plate']]
    if backend == 'legacy':
        return {'plate': plates[0]['plate'] if plates else None, 'count': len(plates), 'plates': plates}
    return {'plate': recognized[0]['plate'] if recognized else None,
            'count': len(plates), 'recognized_count': len(recognized), 'backend': backend, 'plates': plates}
