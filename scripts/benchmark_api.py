"""Measure real localhost HTTP latency of the current YOLO API, sequentially."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
import time

import cv2
import httpx
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--requests', type=int, default=30)
    parser.add_argument('--output', type=Path, default=Path('evaluation/response_time.json'))
    args = parser.parse_args()
    if args.requests < 1:
        parser.error('--requests must be positive')
    root = Path(__file__).resolve().parents[1]
    car = cv2.imread(str(root / 'araba.jpg'))
    if car is None:
        raise ValueError('Cannot load araba.jpg')
    ok, doubled = cv2.imencode('.png', np.vstack([car, car]))
    assert ok
    cases = [('single_car', (root / 'araba.jpg').read_bytes(), 'image/jpeg', 1),
             ('two_car_composite', doubled.tobytes(), 'image/png', 2)]
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    results = {}
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'plaka.api:app', '--host',
                                    '127.0.0.1', '--port', str(port)], cwd=root, stdout=log, stderr=log)
        try:
            with httpx.Client(base_url=f'http://127.0.0.1:{port}', trust_env=False, timeout=30) as client:
                for _ in range(100):
                    if process.poll() is not None:
                        log.seek(0)
                        raise RuntimeError(log.read().decode())
                    try:
                        if client.get('/health').status_code == 200:
                            break
                    except httpx.ConnectError:
                        pass
                    time.sleep(.1)
                else:
                    raise RuntimeError('API startup timeout')
                for name, data, mime, count in cases:
                    def request():
                        start = time.perf_counter()
                        response = client.post('/read', files={'file': (name, data, mime)})
                        response.raise_for_status()
                        body = response.json()
                        duration = (time.perf_counter() - start) * 1000
                        assert body['backend'] == 'yolo'
                        assert body['count'] == body['recognized_count'] == count
                        assert [item['plate'] for item in body['plates']] == ['35 WEB 001'] * count
                        return duration
                    first = request()
                    for _ in range(3):
                        request()
                    times = [request() for _ in range(args.requests)]
                    results[name] = {
                        'sample_count': args.requests, 'image_bytes': len(data),
                        'first_request_ms': first, 'mean_ms': float(np.mean(times)),
                        'p50_ms': float(np.percentile(times, 50)), 'p95_ms': float(np.percentile(times, 95)),
                        'p99_ms': float(np.percentile(times, 99)), 'min_ms': min(times), 'max_ms': max(times),
                        'all_responses_verified': True, 'samples_ms': times,
                    }
                    print(name, 'mean_ms', round(np.mean(times), 2), 'p95_ms', round(np.percentile(times, 95), 2), flush=True)
        finally:
            process.terminate()
            process.wait(timeout=10)
    report = {'measured_at_utc': datetime.now(timezone.utc).isoformat(),
              'platform': platform.platform(), 'machine': platform.machine(), 'python': platform.python_version(),
              'backend': 'yolo', 'execution': 'CPU, local Uvicorn, real localhost HTTP; not Docker',
              'method': 'Sequential requests; 3 warmups per case excluded. First requests excluded from warm statistics. First single-car request includes lazy model initialization; server process startup is excluded. Multipart upload, inference, PNG/base64 response transfer and JSON decode included.',
              'limitations': 'Two inputs only; second is a duplicated car composite. No concurrency, production throughput or representative traffic benchmark. Other machine load not controlled; percentiles are empirical.',
              'cases': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
