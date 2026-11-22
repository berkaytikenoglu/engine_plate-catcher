import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cv2

from .dataset import read_image


def process(model, kind, source, output, limit=300, capture_factory=None):
    if kind not in ('image', 'video', 'camera') or limit < 1:
        raise ValueError("Invalid media parameters")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {"kind": kind, "frames": []}
    capture = None
    try:
        if kind != 'image':
            capture = (capture_factory or cv2.VideoCapture)(source)
            if not capture.isOpened():
                raise ValueError("Cannot open media source")
            if kind == 'video':
                fps = capture.get(cv2.CAP_PROP_FPS)
                if not math.isfinite(fps) or fps <= 0:
                    raise ValueError("Video has no valid frame rate")
        index = 0
        while kind != 'camera' or index < limit:
            if kind == 'image':
                frame = read_image(source)
            else:
                ok, frame = capture.read()
                if not ok:
                    if kind == 'camera' or index == 0:
                        raise ValueError("Cannot capture frame")
                    break
            captured = datetime.now(timezone.utc).isoformat() if kind == 'camera' else None
            detections = model.predict(frame)
            for detection in detections:
                a, b, c, d = detection['bbox']
                cv2.rectangle(frame, (a, b), (c - 1, d - 1), (0, 255, 0), 2)
                cv2.putText(frame, detection['text'], (a, max(12, b)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
            filename = f"frame-{index:06d}.png"
            if not cv2.imwrite(str(output / filename), frame):
                raise ValueError("Cannot write annotated frame")
            record = {"frame": index, "image": filename, "plates": detections}
            if kind == 'video':
                record['video_time_seconds'] = index / fps
            elif kind == 'camera':
                record['captured_at'] = captured
            report['frames'].append(record)
            index += 1
            if kind == 'image':
                break
        (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        return report
    finally:
        if capture is not None:
            capture.release()
