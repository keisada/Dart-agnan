
import sys
from pathlib import Path

import cv2
import numpy as np


def detect_board(image_path: str):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("image not found")

    height, width = image.shape[:2]

    scale = min(1.0, 1000 / max(width, height))

    smaller = cv2.resize(
        image, None, fx=scale, fy=scale
    )

    gray = cv2.cvtColor(smaller, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)

    edges = cv2.Canny(blurred, 50, 120)

    kernel = np.ones((3, 3), np.uint8)

    edges = cv2.morphologyEx(edges,cv2.MORPH_CLOSE,kernel)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    h, w = edges.shape[:2]
    candidates = []

    for contour in contours:
        if len(contour) < 5:
            continue
        area = cv2.contourArea(contour)

        if area < w * h * 0.03:
            continue

        ellipse = cv2.fitEllipse(contour)

        (cx, cy), (axis1, axis2), angle = ellipse

        ratio = min(axis1, axis2) / max(axis1, axis2)

        if ratio < 0.45:
            continue

        ellipse_area = np.pi * axis1 * axis2 / 4

        if not (0.05 * w * h < ellipse_area < 0.85 * w * h):
            continue

        candidates.append((area, ellipse))

    if not candidates:
        return None

    best_area, best_ellipse = max(
        candidates,
        key=lambda candidate: candidate[0]
    )

    result = smaller.copy()

    cv2.ellipse(result,best_ellipse,(0, 0, 255),3)

    (cx, cy), (axis1, axis2), angle = best_ellipse

    cv2.circle(result,(round(cx), round(cy)),5,(0, 255, 0), -1)

    directory = Path(image_path).parent

    cv2.imwrite(str(directory / "edges.jpg"),edges)

    cv2.imwrite(str(directory / "detected.jpg"),result)

    return best_ellipse


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Podaj ścieżkę do zdjęcia")
        sys.exit(1)

    detect_board(sys.argv[1])
