"""Build the Phatsa engine verification ZIP from a folder of photos plus labels.json.

labels.json: {"foto1.jpg": ["34 ABC 123"], "bos.jpg": []} — every photo, its plates, [] for none.
Usage: python scripts/phatsa_test_zip.py [folder] [output.zip]   (default: deneme/ → phatsa-test.zip)
Also scores this engine on the same photos, with Phatsa's text normalisation, before you upload.
"""
import json
import re
import sys
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from plaka.ocr import load_image
from plaka.pipeline import read_detected_plates

ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}


def normalise(text):
    # Phatsa compares upper-case text without spaces, hyphens, dots or underscores.
    return re.sub(r'[\s\-._]', '', text.upper())


def load_labels(folder):
    path = folder / 'labels.json'
    if not path.is_file():
        sys.exit(f'{path} yok. Örnek: {{"foto1.jpg": ["34 ABC 123"], "bos.jpg": []}}')
    labels = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(labels, dict):
        sys.exit('labels.json bir nesne olmalı: {"dosya.jpg": ["plaka", ...]}')
    problems = []
    for name, plates in labels.items():
        if not (folder / name).is_file() or Path(name).name != name:
            problems.append(f'{name}: klasörde böyle bir dosya yok')
        elif Path(name).suffix.lower() not in EXTENSIONS:
            problems.append(f'{name}: desteklenmeyen tür (jpg, png, webp)')
        if not isinstance(plates, list) or not all(isinstance(p, str) and p.strip() for p in plates):
            problems.append(f'{name}: değer plaka listesi olmalı, plaka yoksa []')
    if not 10 <= len(labels) <= 2000:
        problems.append(f'{len(labels)} etiketli fotoğraf var; Phatsa 10–2000 ister')
    if problems:
        sys.exit('labels.json sorunları:\n- ' + '\n- '.join(problems))
    return labels


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'deneme'
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'phatsa-test.zip'
    labels = load_labels(folder)
    unlabeled = [p.name for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS and p.name not in labels]
    if unlabeled:
        print(f'Etiketsiz, ZIP\'e girmeyen {len(unlabeled)} fotoğraf: {", ".join(sorted(unlabeled))}')

    correct = 0
    for name, expected in sorted(labels.items()):
        got = sorted(normalise(item['plate']) for item in read_detected_plates(load_image(folder / name))
                     if item['plate'])
        ok = got == sorted(normalise(p) for p in expected)
        correct += ok
        if not ok:
            print(f'  ✗ {name}: beklenen {expected or "plaka yok"}, okunan {got or "plaka yok"}')
    print(f'Yerel ön skor: {correct}/{len(labels)} fotoğraf tam doğru (%{100 * correct / len(labels):.1f}). '
          'Phatsa kendi ölçümünü yapar; bu yalnız ön kontroldür.')

    # Photos are already compressed; no training was done here, so there is no train_hashes.txt.
    with ZipFile(output, 'w', compression=ZIP_STORED) as archive:
        archive.writestr('labels.json', json.dumps(labels, ensure_ascii=False, indent=2))
        for name in sorted(labels):
            archive.write(folder / name, name)
    print(f'Hazır: {output}')


if __name__ == '__main__':
    main()
