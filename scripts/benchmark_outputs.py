"""Compare output payload sizes and warm sequential HTTP latency on a running API."""
import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import random
import time
from zipfile import ZipFile

import httpx
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8001')
    parser.add_argument('--requests', type=int, default=30)
    parser.add_argument('--output', type=Path, default=Path('evaluation/output_formats.json'))
    args = parser.parse_args()
    if args.requests < 1:
        parser.error('--requests must be positive')
    data = (Path(__file__).resolve().parents[1] / 'araba.jpg').read_bytes()
    measurements = {name: [] for name in ['json', 'metadata', 'zip']}
    sizes = {name: [] for name in measurements}
    with httpx.Client(base_url=args.url, trust_env=False, timeout=60) as client:
        def request(mode):
            start = time.perf_counter()
            response = client.post('/read', params={'output': mode}, files={'file': ('araba.jpg', data, 'image/jpeg')})
            milliseconds = (time.perf_counter() - start) * 1000
            response.raise_for_status()
            if mode == 'zip':
                assert response.headers['content-type'] == 'application/zip'
                with ZipFile(BytesIO(response.content)) as archive:
                    assert archive.testzip() is None
                    body = json.loads(archive.read('sonuc.json'))
                    assert archive.read(body['plates'][0]['image_file']).startswith(b'\x89PNG')
            else:
                body = response.json()
                assert ('image' in body['plates'][0]) == (mode == 'json')
            assert body['plate'] == '35 WEB 001'
            assert body['count'] == body['recognized_count'] == 1
            return milliseconds, len(response.content)
        for mode in measurements:
            for _ in range(3): request(mode)
        rng = random.Random(42)
        for _ in range(args.requests):
            order = list(measurements)
            rng.shuffle(order)
            for mode in order:
                duration, size = request(mode)
                measurements[mode].append(duration)
                sizes[mode].append(size)
    report = {
        'measured_at_utc': datetime.now(timezone.utc).isoformat(), 'url': args.url,
        'method': 'Same araba.jpg; 3 warmups per format excluded; shuffled sequential format order (seed 42); real HTTP, full response body transfer; validation/parsing excluded from timer.',
        'limitations': 'Single small image, local connection, no concurrency or controlled system load. Smaller payload does not guarantee faster inference.',
        'formats': {mode: {'requests': args.requests, 'mean_ms': float(np.mean(times)),
                            'p50_ms': float(np.percentile(times, 50)), 'p95_ms': float(np.percentile(times, 95)),
                            'response_bytes': sorted(set(sizes[mode])), 'samples_ms': times}
                    for mode, times in measurements.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({key:value for key,value in report.items() if key != 'formats'}, indent=2))
    for mode, item in report['formats'].items():
        print(mode, {key:value for key,value in item.items() if key != 'samples_ms'})


if __name__ == '__main__':
    main()
