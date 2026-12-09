from dataclasses import dataclass

import cv2
import numpy as np

from app.services.vision.config import VISION
from app.services.vision.dart_geometry import DartShape
from app.services.vision.dart_tip_model import find_local_peaks


@dataclass(frozen=True)
class TipCandidate:
    point: tuple[float, float]
    source: str
    confidence: float
    peak: float | None = None
    rejected: str | None = None


def _neighborhood(radius):
    size = 2 * radius + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def rank_tips(before, after, valid, changed, evidence, shape: DartShape | None, novel):
    old = cv2.dilate(np.where(valid, before, 0).astype(np.float32), _neighborhood(VISION.old_tip_radius))
    change_distance = cv2.distanceTransform((changed == 0).astype(np.uint8), cv2.DIST_L2, 5)
    novel_nearby = cv2.dilate(novel, _neighborhood(VISION.peak_change_radius)) > 0
    support = cv2.dilate(evidence, _neighborhood(4)).astype(np.float32) / 255
    peaks = find_local_peaks(np.where(valid, after, 0), min_val=VISION.min_peak, min_dist=8, max_darts=12)
    ranked = []
    for x, y, peak in peaks:
        point = np.array((x, y), dtype=np.float64)
        near = max(0.0, 1 - change_distance[y, x] / (VISION.peak_change_radius + 1))
        reject = None
        if not near:
            reject = "outsideDifference"
        elif old[y, x] >= min(VISION.strong_peak, peak * 0.5):
            reject = "alreadyPresent"
        elif not novel_nearby[y, x]:
            reject = "existingContour"

        confidence = 0.16 + 0.47 * min(peak / 0.65, 1) + 0.18 * near + 0.10 * support[y, x]
        if shape is not None:
            a, b = shape.endpoints
            offset = b - a
            perpendicular = abs(offset[0] * (point[1] - a[1]) - offset[1] * (point[0] - a[0]))
            distance = perpendicular / max(1.0, float(np.linalg.norm(offset)))
            confidence += 0.08 * shape.continuity * max(0, 1 - distance / 12)
            if shape.tip is not None:
                confidence += 0.19 * max(0, 1 - np.linalg.norm(point - shape.tip) / 16)
                direction = np.subtract(shape.flight, shape.tip)
                length_squared = float(direction @ direction)
                if (
                    length_squared > 0
                    and (point - shape.tip) @ direction >= length_squared * (1 - VISION.flight_zone_fraction)
                    and distance <= VISION.flight_zone_half_width
                ):
                    confidence -= 0.24
                    reject = reject or "flightEnd"

        confidence = float(np.clip(confidence, 0, 1))
        if confidence < VISION.min_confidence:
            reject = reject or "belowConfidence"
        ranked.append(TipCandidate((float(x), float(y)), "model", confidence, peak, reject))

    if shape is not None and shape.tip is not None:
        x, y = np.rint(shape.tip).astype(int)
        if 0 <= y < valid.shape[0] and 0 <= x < valid.shape[1] and valid[y, x]:
            reject = None if novel_nearby[y, x] and old[y, x] < VISION.strong_peak else "existingContour"
            ranked.append(TipCandidate(shape.tip, "geometry", 0.47 + 0.16 * shape.continuity, rejected=reject))

    return sorted(ranked, key=lambda candidate: candidate.confidence, reverse=True)
