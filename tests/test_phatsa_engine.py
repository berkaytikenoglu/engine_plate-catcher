import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from plaka import api

client = TestClient(api.app)
CAR = (Path(__file__).resolve().parents[1] / 'araba.jpg').read_bytes()
TASK = '/v1/tasks/plate.read'


def test_info_shape():
    body = client.get('/v1/info').json()
    assert set(body) == {'name', 'tasks', 'card'}
    assert body['tasks'][0]['id'] == 'plate.read'
    assert all(0 <= value <= 1 for value in body['card']['metrics'].values())


def test_plate_read_contract():
    response = client.post(TASK, content=CAR, headers={'Content-Type': 'image/jpeg'})
    assert response.status_code == 200, response.text
    [plate] = response.json()['plates']
    assert plate['text'] == '35 WEB 001'
    assert 0 <= plate['confidence'] <= 1
    x, y, w, h = plate['box']
    assert w > 0 and h > 0
    header, encoded = plate['image'].split(',', 1)
    assert header == 'data:image/png;base64'
    crop = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_COLOR)
    assert crop.shape[:2] == (h + 20, w + 20)  # 10 px padding on each side, inside the image


def test_no_plate_is_empty_list():
    ok, data = cv2.imencode('.png', np.full((100, 300, 3), 255, np.uint8))
    assert client.post(TASK, content=data.tobytes()).json() == {'plates': []}


def test_key_required_when_set(monkeypatch):
    monkeypatch.setenv('PHATSA_ENGINE_KEY', 'gizli')
    for method, path in (('get', '/v1/info'), ('post', TASK)):
        response = getattr(client, method)(path, headers={'Authorization': 'Bearer yanlis'})
        assert response.status_code == 401
        assert response.json() == {'error': {'message': 'Anahtar geçersiz.'}}
    response = client.get('/v1/info', headers={'Authorization': 'Bearer gizli'})
    assert response.status_code == 200


def test_errors_use_phatsa_format(monkeypatch):
    assert client.post(TASK, content=b'').json() == {'error': {'message': 'Empty image'}}
    response = client.post(TASK, content=b'not an image')
    assert response.status_code == 400 and 'message' in response.json()['error']
    response = client.post(TASK, content=b'x' * (api.ENGINE_MAX_BYTES + 1))
    assert response.status_code == 413 and 'error' in response.json()
    monkeypatch.setattr(api, 'LOCK_TIMEOUT', .01)
    with api.ocr_lock:
        response = client.post(TASK, content=CAR)
    assert response.status_code == 503 and response.headers['Retry-After'] == '5'
    assert 'error' in response.json()
