from dataclasses import dataclass

import cv2
import numpy as np

from app.services.vision.config import VISION
from app.services.vision.dart_detector import ImageAlignmentError


class CameraMovedError(ValueError):
    pass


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


def _static_residual(reference: BoardFrame, frame: BoardFrame, mask: np.ndarray) -> float:
    # Subsample, compensate exposure and ignore the fraction occupied by darts.
    valid = (mask & reference.coverage & frame.coverage)[::4, ::4]
    if not valid.any():
        return float("inf")
    delta = frame.image[::4, ::4][valid].astype(np.int16) - reference.image[::4, ::4][valid]
    residual = np.max(np.abs(delta - np.median(delta, axis=0)), axis=1)
    return float(np.percentile(residual, 85))


def align_to_calibration(reference, frame, points, canonical, mask, align) -> BoardFrame:
    """Use the calibration photo as the immutable anchor for every camera frame."""
    if np.array_equal(frame, reference):
        return canonical

    size = canonical.image.shape[0]
    fixed = warp_board(frame, canonical.to_board, size, "fixed")
    fixed_error = _static_residual(canonical, fixed, mask)
    samples = canonical.image[::8, ::8][(mask & canonical.coverage)[::8, ::8]]
    if samples.size and fixed_error <= VISION.stationary_residual and np.ptp(np.percentile(samples, (10, 90))) >= 30:
        return BoardFrame(fixed.image, fixed.coverage, fixed.to_board, "fixed", residual=fixed_error)
    try:
        forward, _, _ = align(reference, frame)
    except ImageAlignmentError:
        if fixed_error <= VISION.max_static_error:
            return BoardFrame(fixed.image, fixed.coverage, fixed.to_board, "fixed", residual=fixed_error)
        raise

    anchors = project(points, canonical.to_board)
    moved = project(points, canonical.to_board @ forward)
    motion = float(np.max(np.linalg.norm(moved - anchors, axis=1)))
    if not np.isfinite(motion) or motion > VISION.max_calibration_motion_px:
        raise CameraMovedError("Przesunięto kamerę. Wykonaj ponowną kalibrację tarczy.")

    aligned = warp_board(frame, canonical.to_board @ np.linalg.inv(forward), size, "sift")
    aligned_error = _static_residual(canonical, aligned, mask)
    if motion < VISION.stationary_motion_px or (
        fixed_error <= VISION.max_static_error
        and fixed_error - aligned_error < VISION.min_alignment_gain
        and motion < 8
    ):
        return BoardFrame(fixed.image, fixed.coverage, fixed.to_board, "fixed", motion, fixed_error)
    return BoardFrame(aligned.image, aligned.coverage, aligned.to_board, "sift", motion, aligned_error)
