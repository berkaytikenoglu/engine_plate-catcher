"""Small bbox-labelled HF test; offline reruns; no claim of training-set independence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import ssl
import time
from urllib.request import urlopen

import certifi
import numpy as np

from plaka.detector import DEFAULT_MODEL, PlateDetector, iou
from plaka.ocr import load_image

REPO = 'keremberke/license-plate-object-detection'


def fetch(url):
    with urlopen(url, context=ssl.create_default_context(cafile=certifi.where()), timeout=60) as response:
        return response.read()


def match(records, threshold, min_confidence=0.):
    predictions = sorted(((row['file'], item) for row in records for item in row['predictions']
                          if item['detection_confidence'] >= min_confidence),
                         key=lambda pair: -pair[1]['detection_confidence'])
    truth = {row['file']: row['ground_truth'] for row in records}
    used = {key: set() for key in truth}
    hits = []
    for filename, item in predictions:
        scores = iou(item['bbox'], truth[filename]) if truth[filename] else np.array([])
        available = sorted((j for j in range(len(scores)) if j not in used[filename]), key=lambda j: -scores[j])
        hit = bool(available and scores[available[0]] >= threshold)
        if hit:
            used[filename].add(available[0])
        hits.append(hit)
    total = sum(len(boxes) for boxes in truth.values())
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, len(hits) + 1) if hits else np.array([])
    recall = tp / total if total else np.zeros(len(hits))
    ap = float(np.mean([max(precision[recall >= value], default=0.) for value in np.linspace(0, 1, 101)])) if total else None
    return {'true_positives': int(sum(hits)), 'false_positives': len(hits) - int(sum(hits)),
            'false_negatives': total - int(sum(hits)), 'ground_truth_count': total,
            'precision': float(precision[-1]) if len(precision) else 0.,
            'recall': float(recall[-1]) if len(recall) else 0., 'ap101': ap,
            'curve_precision': precision.tolist(), 'curve_recall': recall.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--limit', type=int, default=50)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--output', type=Path, default=Path('evaluation/detector'))
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be positive')
    out = args.output
    (out / 'images').mkdir(parents=True, exist_ok=True)
    manifest_file = out / 'manifest.json'
    if args.download:
        url = f'https://datasets-server.huggingface.co/rows?dataset={REPO}&config=full&split=test&offset=0&length=100'
        first = json.loads(fetch(url))
        total = first['num_rows_total']
        indices = sorted(random.Random(args.seed).sample(range(total), min(total, args.limit)))
        offsets = sorted(set(index // 100 * 100 for index in indices) - {0})
        def page(offset):
            return json.loads(fetch(url.replace('offset=0', f'offset={offset}')))['rows']
        rows = first['rows']
        with ThreadPoolExecutor(max_workers=4) as executor:
            for batch in executor.map(page, offsets): rows.extend(batch)
        selected = [row for row in rows if row['row_idx'] in indices]
        selected.sort(key=lambda row: row['row_idx'])
        def download(entry):
            row = entry['row']
            data = fetch(row['image']['src'])
            filename = f'{entry["row_idx"]:04d}.jpg'
            (out / 'images' / filename).write_bytes(data)
            boxes = [[x, y, x+w, y+h] for x,y,w,h in row['objects']['bbox']]
            return {'row_idx': entry['row_idx'], 'file': filename, 'ground_truth': boxes,
                    'width': row['width'], 'height': row['height'],
                    'sha256': hashlib.sha256(data).hexdigest(),
                    'cached_source': row['image']['src'].split('?')[0]}
        with ThreadPoolExecutor(max_workers=4) as executor:
            samples = list(executor.map(download, selected))
        manifest = {'repository': REPO, 'config': 'full', 'split': 'test', 'total_rows': total,
                    'seed': args.seed, 'samples': samples,
                    'scope': 'Detection-only diagnostic. No plate transcripts. Training-set overlap is not ruled out; not an independent generalization benchmark.'}
        manifest_file.write_text(json.dumps(manifest, indent=2))
    else:
        manifest = json.loads(manifest_file.read_text())
    detector = PlateDetector(DEFAULT_MODEL)
    records = []
    for index, row in enumerate(manifest['samples'], 1):
        path = out / 'images' / row['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        image = load_image(path)
        assert (image.shape[1], image.shape[0]) == (row['width'], row['height'])
        start = time.perf_counter()
        predictions = detector.detect(image, confidence=.001)
        predictions = sorted(predictions, key=lambda item: -item['detection_confidence'])[:100]
        records.append({**row, 'predictions': predictions, 'seconds': time.perf_counter() - start})
        if index % 10 == 0: print(f'Evaluated {index}/{len(manifest["samples"])}', flush=True)
    fixed = match(records, .5, .25)
    by_iou = {f'{threshold:.2f}': match(records, threshold)['ap101'] for threshold in np.linspace(.5, .95, 10)}
    report = {'dataset': {key:value for key,value in manifest.items() if key != 'samples'},
              'model_sha256': hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest(),
              'sample_size': len(records), 'fixed_confidence': .25, 'fixed_iou': .5,
              'fixed_threshold_metrics': {key:value for key,value in fixed.items() if not key.startswith('curve_')},
              'ap101_at_iou': by_iou, 'mean_ap101_50_95': float(np.mean(list(by_iou.values()))),
              'method': 'Single-class greedy score-ordered matching, 101-point interpolation; score floor .001, NMS IoU .45, max 100 detections/image. Not the official COCO evaluator.',
              'records': records}
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    os.environ.setdefault('MPLCONFIGDIR', str(Path('evaluation/.matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    full = match(records, .5)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    axes[0].step(full['curve_recall'], full['curve_precision'], where='post', color='#2563a6')
    axes[0].set(xlabel='Recall', ylabel='Precision', xlim=(0,1), ylim=(0,1.03), title=f"IoU 0.50 · AP101 = {by_iou['0.50']:.3f}")
    axes[1].plot([float(key) for key in by_iou], list(by_iou.values()), 'o-', color='#1b8a78')
    axes[1].set(xlabel='IoU threshold', ylabel='AP101', ylim=(0,1.03), title='Localization sensitivity')
    fig.suptitle(f'YOLO11n: {len(records)} bbox-labelled test images\nDiagnostic only; training overlap unknown; not OCR accuracy', fontsize=11)
    for extension in ['png','pdf','svg']:
        fig.savefig(out / f'detection_metrics.{extension}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(json.dumps({key:value for key,value in report.items() if key != 'records'}, indent=2))


if __name__ == '__main__':
    main()
