import sys
from pathlib import Path

import cv2
import numpy as np

from app.services.vision.config import VISION
from app.services.vision.dart_tip_model import (
    MIN_CANDIDATE_PEAK,
    MIN_RELIABLE_PEAK,
    DartPeak,
    find_local_peaks,
)

MIN_NEW_TIP_PEAK = VISION.min_peak


class ImageAlignmentError(ValueError):
    pass


def estimate_alignment(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Return the before-to-after homography in the original image coordinates."""
    if before.shape != after.shape:
        raise ValueError("Zdjęcia muszą mieć taką samą rozdzielczość")

    height, width = before.shape[:2]
    scale = min(1.0, VISION.sift_long_edge / max(width, height))
    scaled_width = max(1, round(width * scale))
    scaled_height = max(1, round(height * scale))
    if scale < 1:
        new_size = (scaled_width, scaled_height)
        before = cv2.resize(before, new_size, interpolation=cv2.INTER_AREA)
        after = cv2.resize(after, new_size, interpolation=cv2.INTER_AREA)

    gray_before = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    gray_after = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=VISION.sift_features)
    kp_before, des_before = sift.detectAndCompute(gray_before, None)
    kp_after, des_after = sift.detectAndCompute(gray_after, None)

    if des_before is None or des_after is None:
        raise ImageAlignmentError("SIFT nie znalazł wystarczającej liczby cech")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(des_before, des_after, k=2)

    # Test Lowe'a: zostawiamy tylko wyraźnie lepsze dopasowania.
    good_matches = []
    for pair in pairs:
        if len(pair) == 2:
            first, second = pair
            if first.distance < VISION.sift_ratio * second.distance:
                good_matches.append(first)

    if len(good_matches) < VISION.sift_min_matches:
        raise ImageAlignmentError("Za mało dopasowań do wyrównania zdjęć")

    source_points = np.float32([
        kp_before[m.queryIdx].pt for m in good_matches
    ]).reshape(-1, 1, 2)

    target_points = np.float32([
        kp_after[m.trainIdx].pt for m in good_matches
    ]).reshape(-1, 1, 2)

    matrix, inlier_mask = cv2.findHomography(
        source_points, target_points, cv2.RANSAC, VISION.sift_reprojection_px
    )

    inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    if (
        matrix is None
        or not np.isfinite(matrix).all()
        or inliers < VISION.sift_min_matches
        or inliers / len(good_matches) < VISION.sift_min_inlier_ratio
        or np.linalg.matrix_rank(matrix) != 3
    ):
        raise ImageAlignmentError("Nie udało się wiarygodnie wyrównać zdjęć")

    # OpenCV resizes pixel centers, and rounded dimensions can scale each axis differently.
    sx, sy = scaled_width / width, scaled_height / height
    resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return np.linalg.inv(resize) @ matrix @ resize, len(good_matches), inliers


def difference_mask(aligned_before: np.ndarray, after: np.ndarray, valid: np.ndarray) -> np.ndarray:
    aligned_gray = cv2.cvtColor(aligned_before, cv2.COLOR_BGR2GRAY)
    aligned_gray = cv2.GaussianBlur(aligned_gray, (3, 3), 0)
    after_gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    after_gray = cv2.GaussianBlur(after_gray, (3, 3), 0)

    difference = cv2.absdiff(aligned_gray, after_gray)
    _, mask = cv2.threshold(difference, 25, 255, cv2.THRESH_BINARY)
    mask = cv2.bitwise_and(mask, valid)
    return cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
    )


def find_new_tip(
    before_heatmap: np.ndarray,
    after_heatmap: np.ndarray,
    valid: np.ndarray,
    changed: np.ndarray,
) -> tuple[DartPeak | None, str | None]:
    visible_after = after_heatmap[valid]
    if not visible_after.size or float(np.ptp(visible_after)) < MIN_CANDIDATE_PEAK:
        return None, "tipNotLocalized"

    neighborhood = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    nearby_change = cv2.dilate(changed, neighborhood) > 0
    # Matching an old tip needs less tolerance than linking a tip to the shaft.
    tip_neighborhood = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    before_support = cv2.dilate(np.where(valid, before_heatmap, 0.0), tip_neighborhood)
    new_signal = before_support < np.minimum(MIN_RELIABLE_PEAK, after_heatmap * 0.5)
    candidates = find_local_peaks(
        np.where(valid, after_heatmap, 0.0),
        min_val=MIN_NEW_TIP_PEAK,
        max_darts=2,
        candidate_mask=valid & nearby_change & new_signal,
    )
    if not candidates:
        return None, "tipNotLocalized"

    strongest = candidates[0]
    # Weak peaks need a clear lead over other eligible tips.
    competing_strength = MIN_RELIABLE_PEAK if strongest[2] >= MIN_RELIABLE_PEAK else 0.8 * strongest[2]
    if len(candidates) > 1 and candidates[1][2] >= competing_strength:
        return None, "multipleCandidateTips"
    return strongest, None


def detect_dart(before_path: str, after_path: str):
    before = cv2.imread(before_path)
    after = cv2.imread(after_path)
    if before is None or after is None:
        raise ValueError("Nie można wczytać zdjęcia przed lub po rzucie")
    if before.shape != after.shape:
        raise ValueError("Zdjęcia muszą mieć taką samą rozdzielczość")

    height, width = before.shape[:2]
    scale = min(1.0, 1000 / max(width, height))
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    before = cv2.resize(before, new_size)
    after = cv2.resize(after, new_size)
    matrix, matches, inliers = estimate_alignment(before, after)
    aligned_before = cv2.warpPerspective(before, matrix, new_size)
    valid = cv2.warpPerspective(np.full(before.shape[:2], 255, dtype=np.uint8), matrix, new_size)
    valid = cv2.erode(valid, np.ones((5, 5), dtype=np.uint8))
    mask = difference_mask(aligned_before, after, valid)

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

    print(f"Dopasowania SIFT: {matches}")
    print(f"Zgodne punkty RANSAC: {inliers}")
    print(f"Obszary zmian: {len(candidates)} (to nie musi oznaczać liczby lotek)")
    print(f"Wyniki zapisano w: {directory}")
    return candidates


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Użycie: python -m app.services.vision.dart_detector data/before.jpg data/after.jpg")
        sys.exit(1)
    detect_dart(sys.argv[1], sys.argv[2])