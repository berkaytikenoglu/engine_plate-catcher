"""Download the pinned 10.5 MB YOLO nano ONNX model; never run remote Python code."""
import hashlib
import json
from pathlib import Path
import ssl
from urllib.request import urlopen

import certifi

REPO = 'morsetechlab/yolov11-license-plate-detection'
REVISION = '251a30d7daedca065f56e04b0af04052c907c68f'
FILENAME = 'license-plate-finetune-v1n.onnx'
SHA256 = '693133a1db97a3ba1e90068986f80afb72c3fcddb681e57181a89a9a3dc351d6'
TARGET = Path(__file__).resolve().parents[1] / 'models' / 'plate-detector.onnx'


def main():
    TARGET.parent.mkdir(exist_ok=True)
    if TARGET.exists() and hashlib.sha256(TARGET.read_bytes()).hexdigest() == SHA256:
        print('Model already downloaded and SHA256 verified')
        return
    url = f'https://huggingface.co/{REPO}/resolve/{REVISION}/{FILENAME}'
    with urlopen(url, context=ssl.create_default_context(cafile=certifi.where()), timeout=90) as response:
        data = response.read(20 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError('Downloaded model failed SHA256 verification')
    temporary = TARGET.with_suffix('.tmp')
    temporary.write_bytes(data)
    temporary.replace(TARGET)
    TARGET.with_name('source.json').write_text(json.dumps({
        'repository': REPO, 'revision': REVISION, 'filename': FILENAME,
        'sha256': SHA256, 'license': 'AGPL-3.0', 'bytes': len(data),
        'upstream_warning': 'Training source has train/test contamination; validate independently.'}, indent=2))
    print(f'Saved {TARGET}: {len(data)} bytes, SHA256 verified')


if __name__ == '__main__':
    main()
