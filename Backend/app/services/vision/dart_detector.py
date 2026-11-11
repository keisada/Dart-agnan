import sys
from pathlib import Path

import cv2
import numpy as np


def detect_dart(before_path: str, after_path: str):
    before = cv2.imread(before_path)
    after = cv2.imread(after_path)

    if before is None or after is None:
        raise ValueError("Nie można wczytać zdjęcia przed lub po rzucie")

    if before.shape != after.shape:
        raise ValueError("Zdjęcia muszą mieć taką samą rozdzielczość")

    height, width = before.shape[:2]
    scale = min(1.0, 1000 / max(width, height))
    new_size = (round(width * scale), round(height * scale))
    before = cv2.resize(before, new_size)
    after = cv2.resize(after, new_size)

    gray_before = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    gray_after = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=6000)
    kp_before, des_before = sift.detectAndCompute(gray_before, None)
    kp_after, des_after = sift.detectAndCompute(gray_after, None)

    if des_before is None or des_after is None:
        raise ValueError("SIFT nie znalazł wystarczającej liczby cech")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(des_before, des_after, k=2)

    # Test Lowe'a: zostawiamy tylko wyraźnie lepsze dopasowania.
    good_matches = []
    for pair in pairs:
        if len(pair) == 2:
            first, second = pair
            if first.distance < 0.70 * second.distance:
                good_matches.append(first)

    if len(good_matches) < 12:
        raise ValueError("Za mało dopasowań do wyrównania zdjęć")

    source_points = np.float32([
        kp_before[m.queryIdx].pt for m in good_matches
    ]).reshape(-1, 1, 2)

    target_points = np.float32([
        kp_after[m.trainIdx].pt for m in good_matches
    ]).reshape(-1, 1, 2)

    matrix, inlier_mask = cv2.findHomography(
        source_points, target_points, cv2.RANSAC, 4.0
    )

    if matrix is None or inlier_mask is None or int(inlier_mask.sum()) < 20:
        raise ValueError("Nie udało się wiarygodnie wyrównać zdjęć")

    out_h, out_w = gray_after.shape
    aligned_before = cv2.warpPerspective(before, matrix, (out_w, out_h))

    valid = cv2.warpPerspective(
        np.full(gray_before.shape, 255, dtype=np.uint8),
        matrix,
        (out_w, out_h),
    )
    valid = cv2.erode(valid, np.ones((5, 5), dtype=np.uint8))

    aligned_gray = cv2.cvtColor(aligned_before, cv2.COLOR_BGR2GRAY)
    aligned_gray = cv2.GaussianBlur(aligned_gray, (3, 3), 0)
    after_gray = cv2.GaussianBlur(gray_after, (3, 3), 0)

    difference = cv2.absdiff(aligned_gray, after_gray)
    _, mask = cv2.threshold(difference, 25, 255, cv2.THRESH_BINARY)
    mask = cv2.bitwise_and(mask, valid)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
    )

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    result = after.copy()
    candidates = []

    for contour in contours:
        if cv2.contourArea(contour) < 60:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        candidates.append((x, y, w, h))
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Wycinamy największy wykryty obszar zmiany
    directory = Path(after_path).parent

    if candidates:
        x, y, w, h = max(
            candidates,
            key=lambda c: c[2] * c[3]
        )

        padding = 30

        height, width = after.shape[:2]

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(width, x + w + padding)
        y2 = min(height, y + h + padding)

        dart_crop = after[y1:y2, x1:x2]

        cv2.imwrite(
            str(directory / "dart_crop.jpg"),
            dart_crop
        )

    directory = Path(after_path).parent
    cv2.imwrite(str(directory / "aligned_before.jpg"), aligned_before)
    cv2.imwrite(str(directory / "difference_aligned.jpg"), mask)
    cv2.imwrite(str(directory / "dart_candidates_aligned.jpg"), result)

    print(f"Dopasowania SIFT: {len(good_matches)}")
    print(f"Zgodne punkty RANSAC: {int(inlier_mask.sum())}")
    print(f"Obszary zmian: {len(candidates)} (to nie musi oznaczać liczby lotek)")
    print(f"Wyniki zapisano w: {directory}")
    return candidates


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Użycie: python -m app.services.vision.dart_detector data/before.jpg data/after.jpg")
        sys.exit(1)
    detect_dart(sys.argv[1], sys.argv[2])