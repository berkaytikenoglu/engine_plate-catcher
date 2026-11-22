import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from plaka import api, pipeline
from plaka.detector import decode, letterbox
from plaka.ocr import parse_plate


def test_letterbox_geometry_and_nms():
    tensor, transform = letterbox(np.zeros((200, 400, 3), dtype=np.uint8))
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    np.testing.assert_allclose(tensor[:, :, :160], 114/255)
    # Coordinates encode box [100,50,200,100] in a 400x200 source.
    rows = np.array([[240, 280, 160, 80, .9], [240, 280, 160, 80, .8],
                     [10, 160, 80, 60, .7], [240, 280, 160, 80, .1]], dtype=np.float32)
    result = decode(rows.T[None], transform, (200, 400, 3))
    assert len(result) == 2
    assert any(item['bbox'] == [100, 50, 200, 100] for item in result)
    assert result[0]['bbox'][0] == 0
    assert all(item['detection_confidence'] >= .25 for item in result)


def test_empty_and_invalid_detection_outputs():
    assert decode(np.zeros((1, 5, 3)), (1, 1, 0, 0), (640, 640, 3)) == []
    with pytest.raises(ValueError):
        decode(np.zeros((1, 84, 3)), (1, 1, 0, 0), (640, 640, 3))


@pytest.mark.parametrize('text', ['134ABC123', '34ABC123X', '34AB12345'])
def test_partial_plate_strings_are_not_accepted(text):
    assert parse_plate(text) is None


def test_unreadable_detection_is_returned_with_crop(monkeypatch):
    class Detector:
        def detect(self, image):
            return [{'bbox': [1, 1, 50, 20], 'detection_confidence': .9}]
    monkeypatch.setattr(pipeline, 'get_detector', lambda path: Detector())
    monkeypatch.setattr(pipeline, '_engine', lambda: lambda *args, **kwargs: ([['???', .2]], [0]))
    ok, encoded = cv2.imencode('.png', np.zeros((40, 80, 3), dtype=np.uint8))
    assert ok
    response = TestClient(api.app).post('/read', files={'file': ('test.png', encoded.tobytes(), 'image/png')})
    body = response.json()
    assert response.status_code == 200
    assert body['count'] == 1 and body['recognized_count'] == 0
    assert body['plate'] is None
    assert body['plates'][0]['status'] == 'unreadable'
    assert body['plates'][0]['crop_bbox'] == [0, 0, 60, 30]
    assert body['plates'][0]['image'].startswith('data:image/png;base64,')


def test_missing_model_is_reported(monkeypatch):
    monkeypatch.setenv('PLAKA_DETECTOR_MODEL', '/nonexistent/plate.onnx')
    ok, encoded = cv2.imencode('.png', np.zeros((40, 80, 3), dtype=np.uint8))
    assert ok
    response = TestClient(api.app).post('/read', files={'file': ('test.png', encoded.tobytes(), 'image/png')})
    assert response.status_code == 503
