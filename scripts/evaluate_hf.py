"""Evaluate the unchanged HTTP reader on a reproducible, filename-labelled HF subset.

Run from the project root with .venv/bin/python scripts/evaluate_hf.py --download.
No dataset code or remote models are executed. Images remain local.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import ssl
import time
from urllib.parse import quote
from urllib.request import urlopen

import certifi
from fastapi.testclient import TestClient

from plaka.api import app

REPO = 'ahmetyaylalioglu/license_plates_fake_real'
REVISION = '1077177968c965a5b1176dbe24a08663baf00cde'
LABEL = re.compile(r'(\d{2})-([A-Z]{1,3})-(\d{2,4})\.png')


def distance(left, right):
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def fetch(url):
    context = ssl.create_default_context(cafile=certifi.where())
    for attempt in range(3):
        try:
            with urlopen(url, context=context, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--backend', choices=['legacy', 'yolo'], default='legacy')
    parser.add_argument('--output', type=Path, default=Path('evaluation/hf-plates'))
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'manifest.json'
    if args.download:
        info = json.loads(fetch(f'https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}'))
        files = sorted(row['rfilename'] for row in info['siblings'])
        pool = []
        for filename in files:
            match = LABEL.fullmatch(filename)
            if match and 1 <= int(match[1]) <= 81:
                pool.append({'file': filename, 'expected': ' '.join(match.groups())})
        selected = random.Random(args.seed).sample(pool, min(args.limit, len(pool)))
        if not selected:
            raise ValueError('No labelled samples found')
        manifest = {
            'repository': REPO, 'revision': REVISION, 'seed': args.seed,
            'requested_limit': args.limit, 'total_repository_files': len(files),
            'labelled_pool_size': len(pool), 'samples': selected,
            'scope': 'Filename-labelled PNG crops only. Unlabelled JPGs excluded. '
                     'Real/synthetic provenance and license not documented by dataset card. '
                     'Not a full-scene detection or representative traffic benchmark.',
        }
        image_dir = args.output / 'images'
        image_dir.mkdir(exist_ok=True)

        def download(row):
            target = image_dir / row['file']
            if not target.exists():
                data = fetch(f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{quote(row["file"])}')
                target.write_bytes(data)

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(download, selected))
        manifest_path.write_text(json.dumps(manifest, indent=2))
    else:
        manifest = json.loads(manifest_path.read_text())

    records = []
    with TestClient(app) as client:
        for index, row in enumerate(manifest['samples'], 1):
            start = time.perf_counter()
            with (args.output / 'images' / row['file']).open('rb') as image:
                response = client.post('/read', params={'backend': args.backend}, files={'file': (row['file'], image, 'image/png')})
            body = response.json()
            predictions = [item['plate'] for item in body.get('plates', []) if item['plate']]
            primary = predictions[0] if predictions else ''
            expected = row['expected'].replace(' ', '')
            records.append({**row, 'status': response.status_code, 'predictions': predictions,
                            'exact_match': response.status_code == 200 and predictions == [row['expected']],
                            'edit_distance': distance(expected, primary.replace(' ', '')),
                            'expected_characters': len(expected),
                            'seconds': round(time.perf_counter() - start, 4)})
            if index % 10 == 0:
                print(f'Evaluated {index}/{len(manifest["samples"])}', flush=True)
    report = {
        'backend': args.backend,
        'repository': manifest['repository'], 'revision': manifest['revision'],
        'scope': manifest['scope'], 'sample_size': len(records),
        'exact_matches': sum(row['exact_match'] for row in records),
        'exact_match_accuracy': sum(row['exact_match'] for row in records) / len(records),
        'no_read_count': sum(not row['predictions'] for row in records),
        'http_error_count': sum(row['status'] != 200 for row in records),
        'character_error_rate': sum(row['edit_distance'] for row in records) / sum(row['expected_characters'] for row in records),
        'mean_seconds_including_first_request': sum(row['seconds'] for row in records) / len(records),
        'records': records,
    }
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != 'records'}, indent=2))


if __name__ == '__main__':
    main()
