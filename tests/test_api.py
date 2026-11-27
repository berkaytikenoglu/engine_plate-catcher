import base64
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from plaka import api

client = TestClient(api.app)
ROOT = Path(__file__).resolve().parents[1]


def test_health():
    assert client.get('/health').json() == {'status': 'ok'}


def test_car_upload():
    with (ROOT / 'araba.jpg').open('rb') as image:
        response = client.post('/read', files={'file': ('araba.jpg', image, 'image/jpeg')})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body['plate'] == '35 WEB 001'
    assert body['count'] == 1
    assert body['plates'][0]['plate'] == '35 WEB 001'
    assert_crop(body['plates'][0], cv2.imread(str(ROOT / 'araba.jpg')))


@pytest.mark.parametrize('data', [b'', b'not an image'])
def test_invalid_image(data):
    response = client.post('/read', files={'file': ('bad.jpg', data, 'image/jpeg')})
    assert response.status_code == 400


def test_missing_file():
    assert client.post('/read').status_code == 422


def test_large_file():
    response = client.post('/read', files={'file': ('big.jpg', b'x' * (api.MAX_FILE_BYTES + 1))})
    assert response.status_code == 413


def test_no_plate():
    ok, data = cv2.imencode('.png', np.full((100, 300, 3), 255, dtype=np.uint8))
    assert ok
    response = client.post('/read', files={'file': ('blank.png', data.tobytes(), 'image/png')})
    assert response.status_code == 200
    assert response.json() == {'plate': None, 'count': 0, 'recognized_count': 0, 'backend': 'yolo', 'plates': []}


def assert_crop(item, source):
    prefix, encoded = item['image'].split(',', 1)
    assert prefix == 'data:image/png;base64'
    crop = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), cv2.IMREAD_COLOR)
    x1, y1, x2, y2 = item['bbox']
    height, width = source.shape[:2]
    expected = [max(0, x1 - 10), max(0, y1 - 10), min(width, x2 + 10), min(height, y2 + 10)]
    assert item['crop_bbox'] == expected
    left, top, right, bottom = expected
    np.testing.assert_array_equal(crop, source[top:bottom, left:right])


def test_two_cars():
    car = cv2.imread(str(ROOT / 'araba.jpg'))
    source = np.vstack([car, car])
    ok, encoded = cv2.imencode('.png', source)
    assert ok
    response = client.post('/read', files={'file': ('two.png', encoded.tobytes(), 'image/png')})
    assert response.status_code == 200
    body = response.json()
    assert body['count'] == 2
    assert [item['plate'] for item in body['plates']] == ['35 WEB 001', '35 WEB 001']
    for item in body['plates']:
        assert_crop(item, source)
    assert body['plates'][1]['bbox'][1] >= car.shape[0]


def test_split_words_and_edge_padding(monkeypatch):
    from plaka import ocr
    def box(x1, y1, x2, y2, text):
        return [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]], text, .99]
    monkeypatch.setattr(ocr, '_engine', lambda: lambda image: ([
        box(1, 1, 15, 15, '34'), box(18, 1, 39, 15, 'ABC'), box(42, 1, 63, 15, '123'),
        box(110, 70, 199, 99, '06XYZ99')], None))
    source = np.zeros((100, 200, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode('.png', source)
    assert ok
    response = client.post('/read?backend=legacy', files={'file': ('edge.png', encoded.tobytes(), 'image/png')})
    body = response.json()
    assert body['count'] == 2
    assert [item['plate'] for item in body['plates']] == ['34 ABC 123', '06 XYZ 99']
    assert body['plates'][0]['crop_bbox'] == [0, 0, 73, 25]
    assert body['plates'][1]['crop_bbox'] == [100, 60, 200, 100]
    for item in body['plates']:
        assert_crop(item, source)


def test_health_reports_missing_model(monkeypatch):
    monkeypatch.setenv('PLAKA_DETECTOR_MODEL', '/nonexistent/model.onnx')
    assert client.get('/health').status_code == 503


def test_pixel_limit():
    ok, data = cv2.imencode('.png', np.zeros((8000, 8000, 3), dtype=np.uint8))
    assert ok and len(data) < api.MAX_FILE_BYTES
    response = client.post('/read', files={'file': ('huge.png', data.tobytes(), 'image/png')})
    assert response.status_code == 413


def test_busy_server(monkeypatch):
    monkeypatch.setattr(api, 'LOCK_TIMEOUT', .01)
    with api.ocr_lock:
        with (ROOT / 'araba.jpg').open('rb') as image:
            response = client.post('/read', files={'file': ('araba.jpg', image, 'image/jpeg')})
    assert response.status_code == 503
    assert response.headers['Retry-After'] == '5'


def test_panel_page():
    response = client.get('/')
    assert response.status_code == 200
    assert 'text/html' in response.headers['content-type']
    assert "fetch('/read'" in response.text
