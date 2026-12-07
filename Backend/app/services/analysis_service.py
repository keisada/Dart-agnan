import cv2
import numpy as np

from app.services.vision.board_detector import detect_board
from app.services.vision.dart_detector import estimate_alignment, find_new_tip
from app.services.vision.dart_geometry import board_changes, estimate_tip_from_shape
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
        "tipSource": None,
    }


def score_throw(
    before: np.ndarray,
    after: np.ndarray,
    calibration_points: list,
    reference: np.ndarray | None = None,
) -> dict:
    if before.shape != after.shape:
        raise ValueError("Zdjęcia muszą mieć taką samą rozdzielczość")
    if reference is not None and reference.shape != before.shape:
        raise ValueError("Zdjęcie kalibracyjne musi mieć taką samą rozdzielczość")
    calibration_image = before if reference is None else reference
    normalized_before, before_to_board = normalize_board(calibration_image, calibration_points)
    if np.array_equal(before, after):
        return _unscored_throw("noNewDart", "noImageChange")

    size = normalized_before.shape[0]
    # The next throw's baseline is the previous after image. Its pixel
    # coordinates may have moved relative to the original calibration photo.
    if reference is not None and not np.array_equal(reference, before):
        reference_to_before, _, _ = estimate_alignment(reference, before)
        before_to_board = before_to_board @ np.linalg.inv(reference_to_before)
        normalized_before = cv2.warpPerspective(before, before_to_board, (size, size))
    before_to_after, _, _ = estimate_alignment(before, after)
    after_to_board = before_to_board @ np.linalg.inv(before_to_after)
    normalized_after = cv2.warpPerspective(after, after_to_board, (size, size))

    before_coverage = _warp_coverage(before, before_to_board, size)
    after_coverage = _warp_coverage(after, after_to_board, size)
    common = np.where((before_coverage == 255) & (after_coverage == 255), 255, 0).astype(np.uint8)
    overlap = cv2.countNonZero(common)
    if overlap < 0.70 * cv2.countNonZero(before_coverage):
        return _unscored_throw("uncertain", "insufficientOverlap")

    valid = _heatmap_coverage(common)
    frame_size = (TARGET_SIZE, TARGET_SIZE)
    model_before = cv2.resize(normalized_before, frame_size, interpolation=cv2.INTER_AREA)
    model_after = cv2.resize(normalized_after, frame_size, interpolation=cv2.INTER_AREA)
    changed, evidence = board_changes(model_before, model_after, valid)
    changed_count = cv2.countNonZero(changed)
    if changed_count == 0:
        return _unscored_throw("noNewDart", "noImageChange")
    if changed_count > 0.15 * np.count_nonzero(valid):
        return _unscored_throw("uncertain", "largeImageChange")

    peak, reason = find_new_tip(
        predict_heatmap(model_before), predict_heatmap(model_after), valid, changed,
    )
    shape_tip = estimate_tip_from_shape(changed, evidence, TARGET_SIZE * DOUBLE_OUTER_RADIUS_RATIO)
    if shape_tip is not None and (peak is None or np.hypot(peak[0] - shape_tip[0], peak[1] - shape_tip[1]) > 10):
        x, y = shape_tip
        strength = None
        source = "geometry"
    elif peak is not None:
        x, y, strength = peak
        source = "model"
    else:
        return _unscored_throw("uncertain", reason or "tipNotLocalized")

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
        "tipSource": source,
    }
