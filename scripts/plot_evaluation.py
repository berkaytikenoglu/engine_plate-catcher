"""Export measured OCR figures and an optional crop-only recognition ablation."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path('evaluation/.matplotlib').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyBboxPatch
import numpy as np

from plaka.ocr import _engine, load_image, parse_plate

GAP = '∅'
COLORS = ['#2563a6', '#1b8a78', '#d79625']


def align(expected, predicted):
    """Levenshtein alignment; prefer diagonal, then deletion, then insertion on ties."""
    rows, cols = len(expected), len(predicted)
    cost = np.zeros((rows + 1, cols + 1), dtype=int)
    cost[:, 0] = np.arange(rows + 1)
    cost[0, :] = np.arange(cols + 1)
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            cost[i, j] = min(cost[i-1, j-1] + (expected[i-1] != predicted[j-1]),
                             cost[i-1, j] + 1, cost[i, j-1] + 1)
    pairs = []
    i, j = rows, cols
    while i or j:
        if i and j and cost[i, j] == cost[i-1, j-1] + (expected[i-1] != predicted[j-1]):
            pairs.append((expected[i-1], predicted[j-1])); i -= 1; j -= 1
        elif i and cost[i, j] == cost[i-1, j] + 1:
            pairs.append((expected[i-1], GAP)); i -= 1
        else:
            pairs.append((GAP, predicted[j-1])); j -= 1
    return pairs[::-1]


def wilson(success, n):
    z = 1.959963984540054
    p = success / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return center - radius, center + radius


def summarize(records):
    counts = Counter()
    operations = Counter()
    pairs = []
    for row in records:
        expected = row['expected'].replace(' ', '')
        predicted = (row['predictions'][0] if row['predictions'] else '').replace(' ', '')
        exact = row['status'] == 200 and row['predictions'] == [row['expected']]
        counts['exact' if exact else 'no_read' if not row['predictions'] else 'wrong'] += 1
        aligned = align(expected, predicted)
        pairs.extend(aligned)
        for truth, guess in aligned:
            operations['correct' if truth == guess else 'insertion' if truth == GAP
                       else 'deletion' if guess == GAP else 'substitution'] += 1
    total = sum(len(row['expected'].replace(' ', '')) for row in records)
    edits = sum(operations[key] for key in ('insertion', 'deletion', 'substitution'))
    return {'n': len(records), 'outcomes': dict(counts), 'operations': dict(operations),
            'accuracy': counts['exact']/len(records), 'cer': edits/total,
            'expected_characters': total,
            'wilson_95': wilson(counts['exact'], len(records))}, pairs


def save(fig, out, name):
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(out / f'{name}.{extension}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def confusion(pairs, out, name, title):
    alphabet = sorted(set(value for pair in pairs for value in pair if value != GAP)) + [GAP]
    positions = {char: i for i, char in enumerate(alphabet)}
    matrix = np.zeros((len(alphabet), len(alphabet)), dtype=int)
    for truth, predicted in pairs:
        matrix[positions[truth], positions[predicted]] += 1
    # CSV rows carry explicit true labels.
    (out / f'{name}.csv').write_text('true\\pred,' + ','.join(alphabet) + '\n' +
        '\n'.join(char + ',' + ','.join(map(str, row)) for char, row in zip(alphabet, matrix)) + '\n')
    support = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, support, out=np.zeros_like(matrix, dtype=float), where=support > 0)
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), layout='constrained')
    for ax, values, label in zip(axes, [matrix, normalized], ['Counts (log colour scale)', 'Row-normalized proportions']):
        im = ax.imshow(np.ma.masked_equal(values, 0), cmap='Blues',
                       norm=LogNorm(vmin=1, vmax=max(2, matrix.max())) if label.startswith('Counts') else None,
                       **({} if label.startswith('Counts') else {'vmin': 0, 'vmax': 1}))
        ax.set(xticks=range(len(alphabet)), yticks=range(len(alphabet)),
               xticklabels=alphabet, yticklabels=alphabet, xlabel='Predicted character', ylabel='True character', title=label)
        ax.tick_params(labelsize=8)
        for i, j in zip(*np.nonzero(values)):
            ax.text(j, i, str(matrix[i, j]) if label.startswith('Counts') else f'{values[i,j]:.2f}',
                    ha='center', va='center', fontsize=6,
                    color='white' if (values[i,j] > .5 if not label.startswith('Counts') else matrix[i,j] > 15) else '#172a3a')
        fig.colorbar(im, ax=ax, shrink=.65)
    fig.suptitle(title + '\nLevenshtein alignment; ∅ = missing/inserted character; no-read images included', fontsize=13)
    save(fig, out, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=Path('evaluation/hf-plates/report.json'))
    parser.add_argument('--output', type=Path, default=Path('evaluation/figures'))
    parser.add_argument('--ablation', action='store_true', help='Run recognition only on the same already-cropped images')
    args = parser.parse_args()
    report_bytes = args.report.read_bytes()
    baseline = json.loads(report_bytes)
    records = baseline['records']
    if not records:
        raise ValueError('Report contains no records')
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    base_summary, pairs = summarize(records)
    assert math.isclose(base_summary['cer'], baseline['character_error_rate'])
    assert math.isclose(base_summary['accuracy'], baseline['exact_match_accuracy'])
    summaries = {'Current API': base_summary}
    ablation_records = []
    if args.ablation:
        for row in records:
            image = load_image(args.report.parent / 'images' / row['file'])
            raw, _ = _engine()(image, use_det=False, use_cls=False)
            texts = [item[0] for item in raw or []]
            plate = parse_plate(' '.join(texts))
            ablation_records.append({'file': row['file'], 'expected': row['expected'],
                                     'status': 200, 'predictions': [plate] if plate else [], 'raw_text': texts})
        alternate, alternate_pairs = summarize(ablation_records)
        summaries['Recognition only\n(crop diagnostic)'] = alternate
        (out / 'recognition_only.json').write_text(json.dumps(ablation_records, indent=2))
        confusion(alternate_pairs, out, '02_confusion_recognition_only', 'Recognition-only diagnostic: character confusion')
    confusion(pairs, out, '01_confusion_baseline', 'Current API: character confusion')

    names = list(summaries)
    values = list(summaries.values())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout='constrained')
    for i, item in enumerate(values):
        low, high = item['wilson_95']
        axes[0].bar(i, item['accuracy']*100, color=COLORS[i], width=.55)
        axes[0].errorbar(i, item['accuracy']*100,
                        yerr=[[100*(item['accuracy']-low)], [100*(high-item['accuracy'])]], fmt='none', color='#142638', capsize=6)
        axes[0].text(i, min(106, high*100+3), f"{item['outcomes'].get('exact',0)}/{item['n']}", ha='center')
        axes[1].bar(i, item['cer']*100, color=COLORS[i], width=.55)
        axes[1].text(i, item['cer']*100+2, f"{item['cer']*100:.2f}%", ha='center')
    axes[0].set(title='Exact plate accuracy · 95% Wilson interval', ylabel='Exact match (%)', ylim=(0, 112))
    axes[1].set(title='Character error rate (CER)', ylabel='Edit operations / reference characters (%)', ylim=(0, 112))
    for ax in axes:
        ax.set_xticks(range(len(names)), names); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    fig.suptitle('Paired diagnostic on the same 100 labelled plate crops\nCrop-only results; no training or independent validation of the diagnostic', fontsize=12)
    save(fig, out, '03_accuracy_comparison')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout='constrained')
    bottom = np.zeros(len(names))
    for key, label, color in zip(['exact','wrong','no_read'], ['Exact match','Wrong text','No read'], [COLORS[1], COLORS[2], '#b95454']):
        heights = [item['outcomes'].get(key, 0) for item in values]
        axes[0].bar(range(len(names)), heights, bottom=bottom, label=label, color=color, width=.6)
        for i, count in enumerate(heights):
            if count: axes[0].text(i, bottom[i]+count/2, str(count), ha='center', va='center', color='white')
        bottom += heights
    axes[0].set(xticks=range(len(names)), xticklabels=names, ylabel='Images', title='Plate outcomes', ylim=(0, 120))
    axes[0].legend(loc='upper center', ncols=3, fontsize=9)
    for i, (name, item) in enumerate(summaries.items()):
        axes[1].bar(np.arange(3) + (i-(len(names)-1)/2)*.3,
                    [item['operations'].get(key,0) for key in ['substitution','deletion','insertion']],
                    width=.3, color=COLORS[i], label=name.replace('\n',' '))
    axes[1].set(xticks=range(3), xticklabels=['Substitution','Deletion','Insertion'], ylabel='Character edit operations', title='Aligned OCR errors (including no reads)')
    axes[1].legend(fontsize=8)
    save(fig, out, '04_error_analysis')

    times = np.array([row['seconds'] for row in records])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout='constrained')
    axes[0].hist(times, bins='auto', color=COLORS[0], edgecolor='white')
    axes[0].set(xlabel='Request time (s)', ylabel='Images', title='Current API: request-time distribution')
    axes[1].step(np.sort(times), np.arange(1,len(times)+1)/len(times), where='post', color=COLORS[0])
    for percentile, style in [(50,'--'),(95,':')]:
        number = np.percentile(times,percentile)
        axes[1].axvline(number, linestyle=style, label=f'p{percentile} = {number:.3f} s', color=COLORS[percentile==95])
    axes[1].legend(); axes[1].set(xlabel='Request time (s)', ylabel='Cumulative fraction', title='Empirical latency CDF', ylim=(0,1.04))
    fig.suptitle('Sequential TestClient requests; first request included; no Docker/network or load benchmark', fontsize=11)
    save(fig, out, '05_latency')

    fig, ax = plt.subplots(figsize=(13, 7.5), layout='constrained')
    ax.set(xlim=(0, 13), ylim=(0, 7.5)); ax.axis('off')
    def block(x, y, text, width=2.5, color='#e7eef7'):
        ax.add_patch(FancyBboxPatch((x,y),width,.85,boxstyle='round,pad=.1',facecolor=color,edgecolor='#52708e'))
        ax.text(x+width/2,y+.425,text,ha='center',va='center',fontsize=10)
    ax.text(.2,7,'Local trainable model: MLP, not CNN; not used by HTTP API',weight='bold',fontsize=13)
    for x,text in [(0.2,'Image → grayscale\nresize 32 × 16 → 512'),(3.5,'Dense 512 → 64\ntanh'),(6.8,'Detector: 64 → 4\nsigmoid, one box'),(10,'Reader: 64 → 444\n12 × 37 softmax')]:
        block(x,5.6,text)
    for x1,x2 in [(2.8,3.4),(6.1,6.7)]:
        ax.annotate('',xy=(x2,6),xytext=(x1,6),arrowprops={'arrowstyle':'->'})
    ax.text(6.8,5.05,'Two separate networks; reader takes cropped-image features.\n33,092 detector + 61,692 reader = 94,784 parameters.',fontsize=10)
    ax.text(.2,4.25,'Current HTTP path (measured)',weight='bold',fontsize=13)
    for x,text in [(0.2,'Full image'),(3.5,'RapidOCR text\ndetection + recognition'),(6.8,'Join ≤ 3 text boxes\nTurkish format filter'),(10,'10 px crop padding\nJSON + PNG')]:
        block(x,2.95,text)
    for x1,x2 in [(2.8,3.4),(6.1,6.7),(9.4,9.9)]:
        ax.annotate('',xy=(x2,3.4),xytext=(x1,3.4),arrowprops={'arrowstyle':'->'})
    ax.text(.2,1.95,'Proposed experiment (not implemented or measured)',weight='bold',fontsize=13)
    for x,text in [(0.2,'Full vehicle image'),(3.5,'Plate-trained YOLO\nmultiple boxes + NMS'),(6.8,'Perspective-corrected\ncrop → line recognizer'),(10,'Separate detection /\nreading confidence')]:
        block(x,.65,text,color='#e4f1eb')
    for x1,x2 in [(2.8,3.4),(6.1,6.7),(9.4,9.9)]:
        ax.annotate('',xy=(x2,1.1),xytext=(x1,1.1),arrowprops={'arrowstyle':'->'})
    save(fig, out, '06_architecture')

    summary = {'source_report_sha256':hashlib.sha256(report_bytes).hexdigest(),
               'dataset_revision':baseline['revision'], 'scope':baseline['scope'],
               'experiments':summaries,
               'latency_current_api_seconds':{'p50':float(np.percentile(times,50)), 'p95':float(np.percentile(times,95))},
               'alignment':'Levenshtein; diagonal, deletion, insertion tie order; first prediction only for CER.',
               'limitations':['No plate-negative images: binary confusion matrix, specificity, ROC/AUC unavailable.',
                              'No bounding-box labels: detection IoU/mAP unavailable.',
                              'No training logs or CNN evaluation: training curves unavailable.',
                              'Crop-only diagnostic uses the inspected evaluation set; requires fresh holdout validation.',
                              'Wilson intervals assume independent samples; synthetic/shared-generator dependence is unmodelled.']}
    if ablation_records:
        base_ok = [row['predictions'] == [row['expected']] for row in records]
        alt_ok = [row['predictions'] == [row['expected']] for row in ablation_records]
        summary['paired_changes'] = {'improved':sum(not a and b for a,b in zip(base_ok,alt_ok)),
                                     'regressed':sum(a and not b for a,b in zip(base_ok,alt_ok))}
    (out / 'metrics.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
