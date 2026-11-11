
from pathlib import Path

import cv2
import numpy as np

from app.services.vision.board_detector import detect_board
from app.services.vision.perspective import normalize_board


def analyze_board(image: np.ndarray, calibration_points: list):

    board = detect_board(image)

    if board is None:
        return {
            "boardDetected": False,
            "calibrated": False
        }

    normalized, matrix = normalize_board(
        image,
        calibration_points,
        size=1000
    )

    output_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "normalize.jpg"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not cv2.imwrite(str(output_path), normalized):
        raise OSError("Nie udało się zapisać normalize.jpg")

    return {
        "boardDetected": True,
        "calibrated": True,
        "board": board,
        "normalizedImage": "normalize.jpg"
    }
