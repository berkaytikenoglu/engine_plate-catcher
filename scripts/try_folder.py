"""Read plates in every photo under deneme/ and save annotated copies to deneme/sonuc/."""
import sys
from pathlib import Path

import cv2

from plaka.ocr import load_image
from plaka.pipeline import read_detected_plates

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'deneme'
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def main():
    output = FOLDER / 'sonuc'
    output.mkdir(parents=True, exist_ok=True)
    photos = sorted(p for p in FOLDER.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not photos:
        print(f'{FOLDER} klasöründe fotoğraf yok (jpg, png, bmp, webp).')
        return
    found_any = 0
    for path in photos:
        try:
            image = load_image(path)
        except ValueError:
            print(f'{path.name}: açılamadı')
            continue
        plates = read_detected_plates(image)
        for item in plates:
            x1, y1, x2, y2 = item['bbox']
            color = (0, 200, 0) if item['plate'] else (0, 0, 255)
            label = item['plate'] or f"okunamadi ({item['raw_text'] or '-'})"
            cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), color, 2)
            cv2.putText(image, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
        cv2.imwrite(str(output / f'{path.stem}.png'), image)
        texts = [item['plate'] or f"okunamadı ('{item['raw_text']}')" for item in plates]
        found_any += any(item['plate'] for item in plates)
        print(f"{path.name}: {', '.join(texts) if texts else 'plaka bulunamadı'}")
    print(f'\n{len(photos)} fotoğrafın {found_any} tanesinde plaka okundu. İşaretli görseller: {output}')


if __name__ == '__main__':
    main()
