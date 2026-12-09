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


def resize_matrix(source_size: tuple[int, int], target_size: tuple[int, int]) -> np.ndarray:
    """Map pixel centers between rasters given as (width, height)."""
    sx, sy = np.divide(target_size, source_size)
    return np.float64([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])


def project_heatmap(heatmap: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Resample response values onto a grid of the same size in new coordinates."""
    height, width = heatmap.shape
    result = cv2.warpPerspective(heatmap, matrix, (width, height), flags=cv2.INTER_LINEAR)

    # Inverse interpolation alone can weaken or miss a narrow peak. Preserve
    # each source response in the target pixel containing its projected center.
    y, x = np.indices(heatmap.shape)
    denominator = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        target_x = np.rint((matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / denominator)
        target_y = np.rint((matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / denominator)
    inside = (target_x >= 0) & (target_x < width) & (target_y >= 0) & (target_y < height)
    np.maximum.at(result, (target_y[inside].astype(int), target_x[inside].astype(int)), heatmap[inside])
    return result
