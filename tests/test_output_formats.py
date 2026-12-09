import base64
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from plaka import api, pipeline

client = TestClient(api.app)
ROOT = Path(__file__).resolve().parents[1]


def upload(data, output):
    return client.post('/read', params={'output': output}, files={'file': ('input.png', data, 'image/png')})


def test_download_contains_exact_same_pixels_as_base64():
    data = (ROOT / 'araba.jpg').read_bytes()
    original = upload(data, 'json').json()
    response = upload(data, 'zip')
    assert response.status_code == 200
    assert response.headers['content-type'] == 'application/zip'
    assert 'plakalar.zip' in response.headers['content-disposition']
    assert response.headers['cache-control'] == 'no-store'
    with ZipFile(BytesIO(response.content)) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {'sonuc.json', 'plaka_001.png'}
        result = json.loads(archive.read('sonuc.json'))
        assert result['plate'] == '35 WEB 001'
        assert result['plates'][0]['image_file'] == 'plaka_001.png'
        assert 'image' not in result['plates'][0]
        expected = base64.b64decode(original['plates'][0]['image'].split(',', 1)[1])
        assert archive.read('plaka_001.png') == expected


def test_metadata_does_not_encode_png(monkeypatch):
    monkeypatch.setattr(api.cv2, 'imencode', lambda *args: pytest.fail('Metadata must skip PNG encoding'))
    response = upload((ROOT / 'araba.jpg').read_bytes(), 'metadata')
    assert response.status_code == 200
    result = response.json()
    assert result['plate'] == '35 WEB 001'
    assert result['recognized_count'] == 1
    assert 'image' not in result['plates'][0]
    assert 'image_file' not in result['plates'][0]
    assert result['plates'][0]['crop_bbox'] == [189, 105, 343, 160]


def test_zip_keeps_multiple_and_unreadable_detections(monkeypatch):
    class Detector:
        def detect(self, image):
            return [{'bbox': [1, 1, 30, 20], 'detection_confidence': .9},
                    {'bbox': [40, 1, 75, 20], 'detection_confidence': .8}]
    monkeypatch.setattr(pipeline, 'get_detector', lambda path: Detector())
    # The first plate is read at once; the second stays unreadable through every attempt
    texts = iter(['34ABC123'] + ['???'] * 10)
    monkeypatch.setattr(pipeline, '_engine', lambda: lambda *args, **kwargs: ([[next(texts), .9]], [0]))
    ok, encoded = cv2.imencode('.png', np.zeros((40, 80, 3), dtype=np.uint8))
    assert ok
    response = upload(encoded.tobytes(), 'zip')
    with ZipFile(BytesIO(response.content)) as archive:
        result = json.loads(archive.read('sonuc.json'))
        assert result['count'] == 2 and result['recognized_count'] == 1
        assert result['plates'][1]['plate'] is None
        assert result['plates'][1]['status'] == 'unreadable'
        assert archive.read('plaka_002.png').startswith(b'\x89PNG')


def test_empty_zip_has_metadata():
    ok, encoded = cv2.imencode('.png', np.full((100, 200, 3), 255, dtype=np.uint8))
    assert ok
    response = upload(encoded.tobytes(), 'zip')
    with ZipFile(BytesIO(response.content)) as archive:
        assert archive.namelist() == ['sonuc.json']
        assert json.loads(archive.read('sonuc.json'))['count'] == 0


def test_unknown_output_rejected():
    assert upload((ROOT / 'araba.jpg').read_bytes(), 'unknown').status_code == 422
