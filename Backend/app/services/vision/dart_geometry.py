from dataclasses import dataclass

import cv2
import numpy as np

from app.services.vision.config import VISION


def board_changes(
    before: np.ndarray, after: np.ndarray, valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure local color changes after removing a global exposure shift."""
    before = cv2.GaussianBlur(before, (3, 3), 0)
    after = cv2.GaussianBlur(after, (3, 3), 0)
    delta = cv2.subtract(after, before, dtype=cv2.CV_16S)
    sample = delta[::4, ::4][valid[::4, ::4]]
    if sample.size:
        delta -= np.rint(np.median(sample, axis=0)).astype(np.int16)
    evidence = np.clip(np.max(np.abs(delta), axis=2), 0, 255).astype(np.uint8)
    evidence[~valid] = 0

    mask = cv2.inRange(evidence, VISION.difference_threshold, 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    mask[~valid] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    significant = stats[:, cv2.CC_STAT_AREA] >= VISION.min_component_area
    significant[0] = False
    return significant[labels].astype(np.uint8) * 255, evidence


def _shaft_support(changed: np.ndarray, points: np.ndarray) -> np.ndarray | None:
    lines = cv2.HoughLinesP(changed, 1, np.pi / 180, 14, minLineLength=16, maxLineGap=20)
    if lines is None:
        return None

    best_strength = 0.0
    best_support = None
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        axis = np.float32((x2 - x1, y2 - y1))
        axis /= np.linalg.norm(axis)
        offset = points - np.float32((x1, y1))
        along = np.rint(offset @ axis).astype(int)
        nearby = np.abs(offset @ np.float32((-axis[1], axis[0]))) <= 5
        projection = np.unique(along[nearby])
        # A wire or a similarly colored board section can break the visible shaft.
        runs = np.split(projection, np.flatnonzero(np.diff(projection) > 22) + 1)
        longest = max(runs, key=lambda run: run[-1] - run[0])
        low, high = longest[0], longest[-1]
        if high - low < 24:
            continue
        support = nearby & (along >= low) & (along <= high)
        strength = (high - low) * np.sqrt(np.count_nonzero(support))
        if strength > best_strength:
            best_strength = strength
            best_support = points[support]
    return best_support


@dataclass(frozen=True)
class DartShape:
    endpoints: np.ndarray
    tip: tuple[float, float] | None
    flight: tuple[float, float] | None
    continuity: float


def describe_dart_shape(changed: np.ndarray, evidence: np.ndarray, radius: float) -> DartShape | None:
    ys, xs = np.nonzero(changed)
    points = np.column_stack((xs, ys)).astype(np.float32)
    shaft = _shaft_support(changed, points)
    if shaft is None:
        return None

    vx, vy, x, y = cv2.fitLine(shaft, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    axis = np.float32((vx, vy))
    normal = np.float32((-vy, vx))
    origin = np.float32((x, y))
    ends = np.percentile((shaft - origin) @ axis, [0.5, 99.5])
    endpoints = origin + ends[:, None] * axis
    center = np.array(changed.shape[::-1]) / 2
    distances = np.linalg.norm(endpoints - center, axis=1)
    if distances.min() > radius + 14:
        return None

    projection = np.unique(np.rint((shaft - origin) @ axis))
    continuity = min(1.0, len(projection) / max(1.0, np.ptp(projection) + 1))
    # The wider end is the flight. Radial position of either end gives no direction.
    offset = points - origin
    along = offset @ axis
    across = np.abs(offset @ normal)
    end_samples = [across[(np.abs(along - end) < 18) & (across <= 19)] for end in ends]
    widths = [float(np.percentile(samples, 90)) if samples.size else 0.0 for samples in end_samples]
    if max(widths) < VISION.min_shape_width or max(widths) < VISION.flight_width_ratio * max(1.0, min(widths)):
        return DartShape(endpoints, None, None, continuity)
    head = int(np.argmin(widths))

    # Follow the shaft a few pixels into a lower-contrast tip, with bounded gaps.
    tip = endpoints[head]
    direction = axis if head == 1 else -axis
    height, width = evidence.shape
    for step in range(1, 13):
        sample = endpoints[head] + step * direction
        col, row = np.rint(sample).astype(int)
        if not (1 <= row < height - 1 and 1 <= col < width - 1):
            break
        if evidence[row - 1:row + 2, col - 1:col + 2].max() >= 11:
            tip = sample
        if np.linalg.norm(sample - tip) > 4:
            break
    flight = endpoints[1 - head]
    return DartShape(endpoints, (float(tip[0]), float(tip[1])), (float(flight[0]), float(flight[1])), continuity)


def estimate_tip_from_shape(changed, evidence, radius):
    shape = describe_dart_shape(changed, evidence, radius)
    return shape.tip if shape is not None else None
