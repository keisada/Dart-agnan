from typing import Optional

import cv2
import numpy as np

def detect_board(image: np.ndarray) -> Optional[dict]:
    if image is None:
        raise ValueError("Image is None")

    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a numpy array")

    original_height, original_width = image.shape[:2]

    if original_height == 0 or original_width == 0:
        raise ValueError("Image has invalid size")

    scale = min(1.0, 1000 / max(original_width, original_height))

    smaller = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
    )

    gray = cv2.cvtColor(smaller, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)

    edges = cv2.Canny(blurred, 50, 120)

    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE,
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

    _, best_ellipse = max(candidates, key=lambda candidate: candidate[0])

    (cx, cy), (axis1, axis2), angle = best_ellipse

    center_x = cx / scale
    center_y = cy / scale
    major_axis = axis1 / scale
    minor_axis = axis2 / scale

    preview = smaller.copy()
    cv2.ellipse(preview, best_ellipse, (0, 0, 255), 3)
    cv2.circle(preview, (round(cx), round(cy)), 5, (0, 255, 0), -1)

    return {
        "centerX": float(center_x),
        "centerY": float(center_y),
        "axis1": float(major_axis),
        "axis2": float(minor_axis),
        "angle": float(angle),
    }