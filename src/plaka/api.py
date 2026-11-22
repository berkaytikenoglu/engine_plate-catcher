"""HTTP interface for the existing plate reader."""
import base64
from io import BytesIO
import json
from threading import Lock
from typing import Literal
from zipfile import ZIP_STORED, ZipFile

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from .ocr import read_plates_image
from .pipeline import read_detected_plates

app = FastAPI(title="Plaka API", version="0.1.0")
MAX_FILE_BYTES = 10 * 1024 * 1024
ocr_lock = Lock()


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/read', responses={200: {'content': {'application/zip': {
    'schema': {'type': 'string', 'format': 'binary'}}},
    'description': 'JSON result, or in-memory ZIP containing sonuc.json and PNG crops.'}})
def read(file: UploadFile = File(...), backend: Literal['yolo', 'legacy'] = 'yolo',
         output: Literal['json', 'metadata', 'zip'] = Query('json', description=
             'json: Base64 PNGs; metadata: text/boxes only, no PNG encoding; zip: download JSON and PNG files.')):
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
    images = []
    for index, item in enumerate(found, 1):
        crop = item.pop('crop')
        if output != 'metadata':
            ok, encoded = cv2.imencode('.png', crop)
            if not ok:
                raise HTTPException(500, 'Cannot encode plate crop')
            if output == 'json':
                item['image'] = 'data:image/png;base64,' + base64.b64encode(encoded).decode('ascii')
            else:
                filename = f'plaka_{index:03d}.png'
                item['image_file'] = filename
                images.append((filename, encoded.tobytes()))
        plates.append(item)
    recognized = [item for item in plates if item['plate']]
    if backend == 'legacy':
        result = {'plate': plates[0]['plate'] if plates else None, 'count': len(plates), 'plates': plates}
    else:
        result = {'plate': recognized[0]['plate'] if recognized else None,
                  'count': len(plates), 'recognized_count': len(recognized), 'backend': backend, 'plates': plates}
    if output == 'zip':
        buffer = BytesIO()
        # PNG is already compressed: storing it avoids redundant ZIP compression.
        with ZipFile(buffer, 'w', compression=ZIP_STORED) as archive:
            archive.writestr('sonuc.json', json.dumps(result, ensure_ascii=False))
            for filename, data in images:
                archive.writestr(filename, data)
        return Response(buffer.getvalue(), media_type='application/zip', headers={
            'Content-Disposition': 'attachment; filename="plakalar.zip"', 'Cache-Control': 'no-store'})
    return result
