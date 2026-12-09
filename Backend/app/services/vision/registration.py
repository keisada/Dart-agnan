from dataclasses import dataclass

import cv2
import numpy as np

from app.services.vision.config import VISION


@dataclass(frozen=True)
class BoardFrame:
    image: np.ndarray
    coverage: np.ndarray
    to_board: np.ndarray
    alignment: str
    corner_motion: float = 0.0
    residual: float | None = None


def project(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float64).reshape(1, -1, 2), matrix)[0]


def board_mask(size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (size // 2, size // 2), round(size * VISION.board_mask_ratio), 255, -1)
    return mask > 0


def warp_board(image: np.ndarray, matrix: np.ndarray, size: int, alignment: str) -> BoardFrame:
    source = np.full(image.shape[:2], 255, dtype=np.uint8)
    return BoardFrame(
        cv2.warpPerspective(image, matrix, (size, size)),
        cv2.warpPerspective(source, matrix, (size, size), flags=cv2.INTER_NEAREST) == 255,
        matrix,
        alignment,
    )


def align_to_calibration(frame: np.ndarray, canonical: BoardFrame) -> BoardFrame:
    """Use the saved homography for every frame from the fixed camera."""
    return warp_board(frame, canonical.to_board, canonical.image.shape[0], "fixed")
