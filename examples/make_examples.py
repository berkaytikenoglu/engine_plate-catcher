from pathlib import Path

import cv2
import numpy as np

PLATES = {'plate_1.jpg': '34 ABC 123', 'plate_2.jpg': '06 AB 1234', 'plate_3.jpg': '35 K 789'}


def main():
    folder = Path(__file__).resolve().parent
    for name, text in PLATES.items():
        image = np.full((140, 480, 3), 255, np.uint8)
        cv2.rectangle(image, (4, 4), (475, 135), (0, 0, 0), 6)
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 5)
        x = (480 - width) // 2
        y = (140 + height) // 2
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 5, cv2.LINE_AA)
        if not cv2.imwrite(str(folder / name), image):
            raise OSError(f'Cannot write {name}')


if __name__ == '__main__':
    main()
