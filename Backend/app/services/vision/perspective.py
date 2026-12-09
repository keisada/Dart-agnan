import cv2
import numpy as np

from app.services.vision.config import VISION

DOUBLE_OUTER_RADIUS_RATIO = VISION.double_radius_ratio


def calibration_matrix(
    source_points: list | np.ndarray,
    width: int,
    height: int,
    size: int = VISION.board_size,
) -> np.ndarray:
    if not isinstance(size, int) or not 256 <= size <= 2048:
        raise ValueError("Rozmiar musi wynosić od 256 do 2048")

    try:
        points = np.asarray(source_points, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("Punkty muszą zawierać liczby") from error

    if points.shape != (4, 2):
        raise ValueError("Musisz podać dokładnie 4 punkty (x, y)")
    if not np.isfinite(points).all():
        raise ValueError("Współrzędne muszą być skończonymi liczbami")
    if np.any(points < 0) or np.any(points >= (width, height)):
        raise ValueError("Punkty znajdują się poza zdjęciem")

    contour = points.reshape(4, 1, 2)
    if not cv2.isContourConvex(contour):
        raise ValueError("Punkty nie tworzą wypukłego czworokąta")
    area = cv2.contourArea(contour, oriented=True)
    if area < 0:
        raise ValueError("Wskaż punkty w kolejności D20, D6, D3 i D11")
    if area < width * height * 0.001:
        raise ValueError("Punkty są zbyt blisko siebie")

    center = size / 2
    radius = size * DOUBLE_OUTER_RADIUS_RATIO
    targets = np.float32([
        [center, center - radius],
        [center + radius, center],
        [center, center + radius],
        [center - radius, center],
    ])
    matrix = cv2.getPerspectiveTransform(points, targets)
    if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError("Nie można wyznaczyć homografii tarczy")
    return matrix


def normalize_board(
    image: np.ndarray,
    source_points: list | np.ndarray,
    size: int = VISION.board_size,
    *,
    matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim not in (2, 3):
        raise ValueError("Nieprawidłowy obraz")
    if matrix is None:
        matrix = calibration_matrix(source_points, image.shape[1], image.shape[0], size)
    return cv2.warpPerspective(image, matrix, (size, size)), matrix


def resize_points(points: np.ndarray, source_size: int, target_size: int) -> np.ndarray:
    return (np.asarray(points) + 0.5) * (target_size / source_size) - 0.5
