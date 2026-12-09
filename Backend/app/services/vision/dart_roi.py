from dataclasses import dataclass

import cv2
import numpy as np

from app.services.vision.config import VISION
from app.services.vision.dart_candidates import TipCandidate
from app.services.vision.dart_geometry import DartShape, describe_dart_shape
from app.services.vision.dart_tip_model import TARGET_SIZE, find_local_peaks, predict_heatmap, resize_model_image
from app.services.vision.perspective import resize_matrix
from app.services.vision.registration import project


PRIMARY_ROI = 256
RETRY_ROI = 384
AUTO_CONFIDENCE = 0.60
REVIEW_CONFIDENCE = 0.58  # An unoriented shaft needs review in the match screen.


@dataclass(frozen=True)
class DartRegion:
    silhouette: np.ndarray
    shape: DartShape
    review_required: bool = False


def _narrow_end(silhouette, shape):
    """Estimate a tip along the whole silhouette when the shaft has no direction."""
    y, x = np.where(silhouette > 0)
    points = np.column_stack((x, y)).astype(np.float64)
    center = points.mean(axis=0)
    values, axes = np.linalg.eigh(np.cov(points.T))
    if values[1] < 1.55 * values[0]:
        return None
    longitudinal = (points - center) @ axes[:, 1]
    lateral = (points - center) @ axes[:, 0]
    ends = np.percentile(longitudinal, [1, 99])
    band = (ends[1] - ends[0]) * 0.22
    samples = [lateral[np.abs(longitudinal - end) <= band] for end in ends]
    if any(not sample.size for sample in samples):
        return None
    widths = [np.ptp(sample) for sample in samples]
    narrow, wide = np.argsort(widths)
    if widths[wide] < VISION.min_shape_width or widths[wide] < VISION.flight_width_ratio * widths[narrow]:
        return None
    endpoints = center + np.outer(ends, axes[:, 1])
    return DartShape(endpoints, tuple(endpoints[narrow]), tuple(endpoints[wide]), shape.continuity)


def new_dart_region(novel: np.ndarray, evidence: np.ndarray) -> DartRegion | None:
    """Find a shaft in a locally supported component of the new-change mask."""
    high_contrast = np.where(evidence >= 2 * VISION.difference_threshold, novel, 0).astype(np.uint8)
    if cv2.countNonZero(high_contrast) < VISION.min_component_area:
        high_contrast = novel
    core = cv2.morphologyEx(high_contrast, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    energy = np.bincount(labels.ravel(), weights=evidence.ravel(), minlength=count)
    radius = VISION.peak_change_radius
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    for label in sorted(range(1, count), key=lambda item: -energy[item])[:4]:
        if stats[label, cv2.CC_STAT_AREA] < VISION.min_component_area:
            continue
        nearby = cv2.dilate((labels == label).astype(np.uint8), kernel) > 0
        silhouette = np.where(nearby, novel, 0).astype(np.uint8)
        shape = describe_dart_shape(silhouette, evidence, TARGET_SIZE * VISION.double_radius_ratio)
        if shape is not None:
            if shape.tip is None:
                estimate = _narrow_end(silhouette, shape)
                if estimate is not None:
                    return DartRegion(silhouette, estimate, review_required=True)
            return DartRegion(silhouette, shape)
    return None


def crop_tip_roi(image: np.ndarray, center: np.ndarray, side: int) -> tuple[np.ndarray, tuple[int, int, int]]:
    height, width = image.shape[:2]
    side = min(side, width, height)
    x, y = np.clip(np.rint(center - (side - 1) / 2).astype(int), (0, 0), (width - side, height - side))
    return image[y:y + side, x:x + side], (int(x), int(y), side)


def _tip_regions(shape: DartShape) -> np.ndarray:
    if shape.tip is not None:
        return np.asarray([shape.tip])
    return shape.endpoints


def _rank_local_peaks(heatmap, model_to_grid, region, valid):
    shape = region.shape
    start, end = shape.endpoints
    axis = end - start
    unit_axis = axis / max(1.0, float(np.linalg.norm(axis)))
    tip_regions = _tip_regions(shape)
    local_distance = cv2.distanceTransform((region.silhouette == 0).astype(np.uint8), cv2.DIST_L2, 5)
    radius = VISION.peak_change_radius
    ranked = []
    peaks = find_local_peaks(heatmap, min_val=VISION.min_peak, min_dist=8, max_darts=None, relative_threshold=0)
    for x, y, peak in peaks:
        point = project((x, y), model_to_grid)[0]
        col, row = np.rint(point).astype(int)
        axis_distance = abs(float(np.dot(point - start, [-unit_axis[1], unit_axis[0]])))
        tip_distance = float(np.min(np.linalg.norm(tip_regions - point, axis=1)))
        reject = None
        difference_distance = float(radius)
        if not (0 <= row < valid.shape[0] and 0 <= col < valid.shape[1] and valid[row, col]):
            reject = "outsideBoard"
        else:
            difference_distance = float(local_distance[row, col])
            if difference_distance > radius:
                reject = "outsideDifference"
            elif axis_distance > radius / 2:
                reject = "offDartAxis"
            elif shape.flight is not None and np.linalg.norm(point - shape.flight) < tip_distance:
                reject = "flightEnd"
            elif tip_distance > radius:
                reject = "outsideTipRegion"
        confidence = (
            0.18 + 0.32 * min(peak / 0.65, 1)
            + 0.16 * max(0, 1 - difference_distance / (radius + 1))
            + 0.18 * max(0, 1 - tip_distance / (radius + 1))
            + 0.11 * max(0, 1 - axis_distance / (radius / 2 + 1))
            + 0.05 * shape.continuity
        )
        if shape.tip is None or region.review_required:
            confidence = min(confidence, REVIEW_CONFIDENCE)
        if confidence < VISION.min_confidence:
            reject = reject or "belowConfidence"
        ranked.append(TipCandidate(tuple(point), "model", float(min(confidence, 1)), peak, reject))
    return ranked


def local_tip_candidates(image, to_board, board_size, region, valid, side, trace, prefix):
    grid_size = (TARGET_SIZE, TARGET_SIZE)
    board_to_grid = resize_matrix((board_size, board_size), grid_size)
    grid_to_image = np.linalg.inv(board_to_grid @ to_board)
    # Unknown direction keeps both ends in view where possible. A directed
    # silhouette centers the crop around its estimated tip.
    anchor = _tip_regions(region.shape).mean(axis=0)
    if side == RETRY_ROI and region.shape.tip is not None:
        anchor = (anchor * 3 + np.asarray(region.shape.flight)) / 4
    center = project(anchor, grid_to_image)[0]
    crop, (x, y, actual_side) = crop_tip_roi(image, center, side)
    translate = np.float64([[1, 0, x], [0, 1, y], [0, 0, 1]])
    model_to_image = translate @ resize_matrix(grid_size, (actual_side, actual_side))
    model_to_grid = board_to_grid @ to_board @ model_to_image
    heatmap = predict_heatmap(crop)
    candidates = _rank_local_peaks(heatmap, model_to_grid, region, valid)
    if trace is not None:
        name = f"{prefix}_roi{side}"
        overlay = image.copy()
        cv2.rectangle(overlay, (x, y), (x + actual_side - 1, y + actual_side - 1), (255, 220, 40), 2)
        axis = np.rint(project(region.shape.endpoints, grid_to_image)).astype(int)
        cv2.line(overlay, tuple(axis[0]), tuple(axis[1]), (0, 210, 255), 2)
        trace.image(f"{name}_rect", overlay)
        trace.image(f"{name}_crop", crop)
        trace.image(f"{name}_unet_input", resize_model_image(crop))
        trace.array(f"{name}_heatmap", heatmap)
        trace.metadata(
            name, cropXYWH=(x, y, actual_side, actual_side), modelToImage=model_to_image,
            modelToBoard=to_board @ model_to_image, anchorImage=center,
        )
    return candidates
