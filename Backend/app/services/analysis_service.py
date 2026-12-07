import cv2
import numpy as np

from app.services.vision.board_detector import detect_board
from app.services.vision.dart_detector import difference_mask, estimate_alignment, find_new_tip
from app.services.vision.dart_tip_model import TARGET_SIZE, interpret_heatmap, predict_heatmap
from app.services.vision.perspective import DOUBLE_OUTER_RADIUS_RATIO, normalize_board
from app.services.vision.scoring import calculate_score, calibrate_rings, score_hit, standard_radii


def _warp_coverage(image: np.ndarray, matrix: np.ndarray, size: int) -> np.ndarray:
    source = np.full(image.shape[:2], 255, dtype=np.uint8)
    return cv2.warpPerspective(source, matrix, (size, size), flags=cv2.INTER_NEAREST)


def _heatmap_coverage(coverage: np.ndarray) -> np.ndarray:
    resized = cv2.resize(coverage, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.erode(resized, np.ones((7, 7), dtype=np.uint8)) == 255


def _heatmap_to_board(points: np.ndarray, size: int) -> np.ndarray:
    return (points + 0.5) * (size / TARGET_SIZE) - 0.5


def analyze_board(image: np.ndarray, calibration_points: list) -> dict:
    normalized, matrix = normalize_board(image, calibration_points)
    size = normalized.shape[0]
    center = (size / 2, size / 2)

    board = detect_board(image)
    try:
        radii = calibrate_rings(normalized)
        scoring_calibration = "detectedRings"
    except ValueError:
        # The four calibration points mark the outer double ring.
        radii = standard_radii(size * DOUBLE_OUTER_RADIUS_RATIO)
        scoring_calibration = "standardRadii"

    heatmap = predict_heatmap(normalized)
    # Ignore peaks near the artificial border created by the perspective warp.
    valid = _heatmap_coverage(_warp_coverage(image, matrix, size))
    prediction = interpret_heatmap(heatmap, valid)
    peaks = prediction.peaks
    darts = []
    if peaks:
        model_points = np.array([(x, y) for x, y, _ in peaks], dtype=np.float64)
        # Undo the model resize, then the homography for the source image coordinates.
        board_points = _heatmap_to_board(model_points, size)
        image_points = cv2.perspectiveTransform(board_points[None, :, :], np.linalg.inv(matrix))[0]

        for (x, y), (board_x, board_y), (_, _, strength) in zip(image_points, board_points, peaks):
            field, score = calculate_score(board_x, board_y, center, radii)
            darts.append({
                "impact": {"x": float(x), "y": float(y)},
                "normalizedImpact": {"x": float(board_x), "y": float(board_y)},
                "peakStrength": strength,
                "field": field,
                "score": score,
            })

    return {
        "boardDetected": board is not None,
        "calibrated": True,
        "board": board,
        "normalizedBoard": {"width": size, "height": size},
        "scoringCalibration": scoring_calibration,
        "detectionStatus": prediction.status,
        "detectionReason": prediction.reason,
        "dartsDetected": len(darts),
        "darts": darts,
        "totalScore": None if prediction.status == "uncertain" else sum(dart["score"] for dart in darts),
    }


def _unscored_throw(status: str, reason: str) -> dict:
    return {
        "detected": False,
        "detectionStatus": status,
        "detectionReason": reason,
        "field": None,
        "sector": None,
        "multiplier": None,
        "score": None,
        "hit": None,
        "imageHit": None,
        "peakStrength": None,
    }


def score_throw(before: np.ndarray, after: np.ndarray, calibration_points: list) -> dict:
    if before.shape != after.shape:
        raise ValueError("Zdjęcia muszą mieć taką samą rozdzielczość")
    normalized_before, before_to_board = normalize_board(before, calibration_points)
    if np.array_equal(before, after):
        return _unscored_throw("noNewDart", "noImageChange")

    size = normalized_before.shape[0]
    before_to_after, _, _ = estimate_alignment(before, after)
    after_to_board = before_to_board @ np.linalg.inv(before_to_after)
    normalized_after = cv2.warpPerspective(after, after_to_board, (size, size))

    before_coverage = _warp_coverage(before, before_to_board, size)
    after_coverage = _warp_coverage(after, after_to_board, size)
    common = np.where((before_coverage == 255) & (after_coverage == 255), 255, 0).astype(np.uint8)
    overlap = cv2.countNonZero(common)
    if overlap < 0.70 * cv2.countNonZero(before_coverage):
        return _unscored_throw("uncertain", "insufficientOverlap")

    # Exclude tiny isolated differences, including noise from registration and JPEG compression.
    mask = difference_mask(normalized_before, normalized_after, common)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    significant = stats[:, cv2.CC_STAT_AREA] >= 60
    significant[0] = False
    changed = np.where(significant[labels], 255, 0).astype(np.uint8)
    changed_count = cv2.countNonZero(changed)
    if changed_count == 0:
        return _unscored_throw("noNewDart", "noImageChange")
    if changed_count > 0.15 * overlap:
        return _unscored_throw("uncertain", "largeImageChange")

    changed_at_model_size = cv2.resize(changed, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
    peak, reason = find_new_tip(
        predict_heatmap(normalized_before),
        predict_heatmap(normalized_after),
        _heatmap_coverage(common),
        changed_at_model_size,
    )
    if peak is None:
        return _unscored_throw("uncertain", reason or "tipNotLocalized")

    x, y, strength = peak
    board_point = _heatmap_to_board(np.array([[[x, y]]], dtype=np.float64), size)
    board_x, board_y = board_point[0, 0]
    image_x, image_y = cv2.perspectiveTransform(board_point, np.linalg.inv(after_to_board))[0, 0]
    center = (size / 2, size / 2)
    result = score_hit(board_x, board_y, center, standard_radii(size * DOUBLE_OUTER_RADIUS_RATIO))

    return {
        "detected": True,
        "detectionStatus": "detected",
        "detectionReason": None,
        **result._asdict(),
        "hit": {"x": float(board_x), "y": float(board_y)},
        "imageHit": {"x": float(image_x), "y": float(image_y)},
        "peakStrength": strength,
    }
