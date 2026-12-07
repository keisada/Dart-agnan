import cv2
import numpy as np

from app.services.vision.board_detector import detect_board
from app.services.vision.dart_tip_model import TARGET_SIZE, interpret_heatmap, predict_heatmap
from app.services.vision.perspective import DOUBLE_OUTER_RADIUS_RATIO, normalize_board
from app.services.vision.scoring import calculate_score, calibrate_rings, standard_radii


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
    source_coverage = np.full(image.shape[:2], 255, dtype=np.uint8)
    coverage = cv2.warpPerspective(source_coverage, matrix, (size, size), flags=cv2.INTER_NEAREST)
    coverage = cv2.resize(coverage, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
    valid = cv2.erode(coverage, np.ones((7, 7), dtype=np.uint8)) == 255
    prediction = interpret_heatmap(heatmap, valid)
    peaks = prediction.peaks
    darts = []
    if peaks:
        model_points = np.array([(x, y) for x, y, _ in peaks], dtype=np.float64)
        # Undo the model resize, then the homography for the source image coordinates.
        board_points = (model_points + 0.5) * (size / TARGET_SIZE) - 0.5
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
