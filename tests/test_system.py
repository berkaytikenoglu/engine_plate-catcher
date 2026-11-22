import json

import cv2
import numpy as np
import pytest

from plaka.cli import main
from plaka.dataset import load_dataset
from plaka.media import process
from plaka.models import Model


@pytest.fixture
def dataset(tmp_path):
    image = np.full((32, 64, 3), 180, dtype=np.uint8)
    assert cv2.imwrite(str(tmp_path / 'a.png'), image)
    path = tmp_path / 'labels.json'
    path.write_text(json.dumps([{'image': 'a.png', 'bbox': [8, 8, 56, 24], 'text': '34ABC'}]))
    return path


def test_training_and_labels(dataset, tmp_path):
    rows = load_dataset(dataset)
    model = Model()
    before = [model.detector.w1.copy(), model.reader.w1.copy()]
    model.train(rows, epochs=3)
    assert not np.array_equal(before[0], model.detector.w1)
    assert not np.array_equal(before[1], model.reader.w1)
    model.save(tmp_path / 'weights')
    restored = Model.load(tmp_path / 'weights')
    assert model.predict(rows[0][0]) == restored.predict(rows[0][0])
    for box, text in [([0, 0, 100, 10], 'ABC'), ([0, 0, 10, 10], 'abc'), ([2, 0, 1, 10], 'ABC')]:
        dataset.write_text(json.dumps([{'image': 'a.png', 'bbox': box, 'text': text}]))
        with pytest.raises(ValueError):
            load_dataset(dataset)


class FixedModel:
    def predict(self, frame):
        return [{'bbox': [8, 8, 56, 24], 'text': '34ABC'}]


class Capture:
    def __init__(self, source):
        self.count = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, key):
        return 25

    def read(self):
        self.count += 1
        return self.count <= 2, np.zeros((32, 64, 3), dtype=np.uint8)

    def release(self):
        self.released = True


@pytest.mark.parametrize('kind', ['image', 'video', 'camera'])
def test_reports(dataset, tmp_path, kind):
    capture = Capture(0)
    out = tmp_path / kind
    report = process(FixedModel(), kind, str(dataset.parent / 'a.png'), out, limit=2, capture_factory=lambda source: capture)
    assert json.loads((out / 'report.json').read_text()) == report
    for index, frame in enumerate(report['frames']):
        assert frame['plates'] == FixedModel().predict(None)
        assert ('video_time_seconds' in frame) == (kind == 'video')
        assert ('captured_at' in frame) == (kind == 'camera')
        if kind == 'video':
            assert frame['video_time_seconds'] == index / 25
        if kind == 'camera':
            from datetime import datetime
            assert datetime.fromisoformat(frame['captured_at']).tzinfo is not None
        annotated = cv2.imread(str(out / frame['image']))
        assert tuple(annotated[20, 8]) == (0, 255, 0)
    assert capture.released == (kind != 'image')


def test_cli(dataset, tmp_path, monkeypatch):
    def run(*arguments):
        monkeypatch.setattr('sys.argv', ['plaka', *map(str, arguments)])
        main()
    weights = tmp_path / 'model.npz'
    run('train', dataset, weights, '--epochs', '2')
    run('image', weights, dataset.parent / 'a.png', tmp_path / 'images')
    assert (tmp_path / 'images' / 'report.json').is_file()
    video = tmp_path / 'sample.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 32))
    assert writer.isOpened(), 'MJPG writer unavailable'
    try:
        for _ in range(2):
            writer.write(np.full((32, 64, 3), 180, dtype=np.uint8))
    finally:
        writer.release()
    run('video', weights, video, tmp_path / 'video')
    report = json.loads((tmp_path / 'video' / 'report.json').read_text())
    assert len(report['frames']) == 2
    assert report['frames'][1]['video_time_seconds'] == pytest.approx(.1)
    run('selfcheck')
