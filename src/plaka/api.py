"""HTTP interface for the existing plate reader, plus the Phatsa engine contract (/v1/*)."""
import base64
import hmac
from io import BytesIO
import json
import os
from pathlib import Path
from threading import Lock

MAX_PIXELS = 50_000_000
# OpenCV reads this at `import cv2` and then rejects huge images from the header, before allocating.
# It only works if cv2 was not imported earlier; the shape check after decoding is the guaranteed limit.
os.environ.setdefault('OPENCV_IO_MAX_IMAGE_PIXELS', str(MAX_PIXELS))
from typing import Literal
from zipfile import ZIP_STORED, ZipFile

import cv2
import numpy as np
from fastapi import FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from .ocr import read_plates_image
from .pipeline import detector, read_detected_plates

app = FastAPI(title="Plaka API", version="0.1.0")
MAX_FILE_BYTES = 10 * 1024 * 1024
ENGINE_MAX_BYTES = 15 * 1024 * 1024  # Phatsa sends images up to 15 MB
LOCK_TIMEOUT = 30  # below Phatsa's 60 s request limit
ocr_lock = Lock()
PANEL = (Path(__file__).parent / 'panel.html').read_text(encoding='utf-8')
ENGINE = json.loads((Path(__file__).parent / 'engine.json').read_text(encoding='utf-8'))


def decode_image(data, limit):
    if len(data) > limit:
        raise HTTPException(413, f'Image exceeds {limit // (1024 * 1024)} MiB')
    if not data:
        raise HTTPException(400, 'Empty image')
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        if 'pixels <=' in str(error):
            raise HTTPException(413, f'Image exceeds {MAX_PIXELS // 1_000_000} megapixels') from error
        image = None
    if image is None:
        raise HTTPException(400, 'Cannot decode image')
    if image.shape[0] * image.shape[1] > MAX_PIXELS:
        raise HTTPException(413, f'Image exceeds {MAX_PIXELS // 1_000_000} megapixels')
    return image


def run_reader(reader, image):
    # The shared OCR engine is used by one request at a time; a bounded wait keeps queues from growing forever.
    if not ocr_lock.acquire(timeout=LOCK_TIMEOUT):
        raise HTTPException(503, 'Server busy, retry later', headers={'Retry-After': '5'})
    try:
        return reader(image, padding=10)
    except FileNotFoundError as error:
        raise HTTPException(503, str(error)) from error
    finally:
        ocr_lock.release()


def encode_png(crop):
    ok, encoded = cv2.imencode('.png', crop)
    if not ok:
        raise HTTPException(500, 'Cannot encode plate crop')
    return encoded.tobytes()


def data_url(png):
    return 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')


@app.get('/', response_class=HTMLResponse, include_in_schema=False)
def panel():
    return PANEL


@app.get('/health')
def health():
    try:
        detector()
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(503, str(error)) from error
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
    image = decode_image(data, MAX_FILE_BYTES)
    found = run_reader(read_detected_plates if backend == 'yolo' else read_plates_image, image)
    plates = []
    images = []
    for index, item in enumerate(found, 1):
        crop = item.pop('crop')
        if output != 'metadata':
            png = encode_png(crop)
            if output == 'json':
                item['image'] = data_url(png)
            else:
                filename = f'plaka_{index:03d}.png'
                item['image_file'] = filename
                images.append((filename, png))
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


# --- Phatsa engine contract: https://phatsa.com/engine-guide.md ---

def engine_error(status, message, headers=None):
    return JSONResponse({'error': {'message': message}}, status, headers=headers)


def engine_key_ok(authorization):
    # Same rule as Phatsa's example engine: no PHATSA_ENGINE_KEY means an open engine (local use only).
    key = os.environ.get('PHATSA_ENGINE_KEY', '')
    return not key or hmac.compare_digest((authorization or '').encode(), f'Bearer {key}'.encode())


@app.get('/v1/info', tags=['phatsa'])
def engine_info(authorization: str | None = Header(None)):
    if not engine_key_ok(authorization):
        return engine_error(401, 'Anahtar geçersiz.')
    return {key: ENGINE[key] for key in ('name', 'tasks', 'card')}


@app.post('/v1/tasks/plate.read', tags=['phatsa'])
async def engine_plate_read(request: Request, authorization: str | None = Header(None)):
    if not engine_key_ok(authorization):
        return engine_error(401, 'Anahtar geçersiz.')
    if int(request.headers.get('content-length') or 0) > ENGINE_MAX_BYTES:
        return engine_error(413, 'Image exceeds 15 MiB')
    data = await request.body()

    def work():
        found = run_reader(read_detected_plates, decode_image(data, ENGINE_MAX_BYTES))
        # Unreadable candidates are left out: Phatsa scores `text` against labels.
        return [{'text': item['plate'], 'confidence': round(item['recognition_confidence'], 4),
                 'box': [x1, y1, x2 - x1, y2 - y1], 'image': data_url(encode_png(item['crop']))}
                for item in found if item['plate'] for x1, y1, x2, y2 in [item['bbox']]]

    try:
        # Inference blocks; the thread pool keeps the event loop free.
        return {'plates': await run_in_threadpool(work)}
    except HTTPException as error:
        return engine_error(error.status_code, error.detail, error.headers)
