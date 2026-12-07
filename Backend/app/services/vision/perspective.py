
import cv2
import numpy as np


DOUBLE_OUTER_RADIUS_RATIO = 0.425


def normalize_board(
    image: np.ndarray,
    source_points: list | np.ndarray,
    size: int = 1000
) -> tuple[np.ndarray, np.ndarray]:

    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Nieprawidłowy obraz")

    if image.ndim not in (2, 3):
        raise ValueError("Nieprawidłowe wymiary obrazu")

    height, width = image.shape[:2]

    if not isinstance(size, int) or not 256 <= size <= 2048:
        raise ValueError(
            "Rozmiar musi wynosić od 256 do 2048"
        )

    try:
        points = np.asarray(
            source_points,
            dtype=np.float32
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Punkty muszą zawierać liczby"
        ) from exc

    if points.shape != (4, 2):
        raise ValueError(
            "Musisz podać dokładnie 4 punkty (x, y)"
        )

    if not np.isfinite(points).all():
        raise ValueError(
            "Współrzędne muszą być skończonymi liczbami"
        )

    if (
        np.any(points[:, 0] < 0)
        or np.any(points[:, 0] >= width)
        or np.any(points[:, 1] < 0)
        or np.any(points[:, 1] >= height)
    ):
        raise ValueError(
            "Punkty znajdują się poza zdjęciem"
        )

    contour = points.reshape(4, 1, 2)

    if not cv2.isContourConvex(contour):
        raise ValueError(
            "Punkty nie tworzą wypukłego czworokąta"
        )

    if cv2.contourArea(contour) < width * height * 0.001:
        raise ValueError(
            "Punkty są zbyt blisko siebie"
        )

    center = size / 2

    radius = size * DOUBLE_OUTER_RADIUS_RATIO

    destination_points = np.array([
        [center, center - radius],
        [center + radius, center],
        [center, center + radius],
        [center - radius, center]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(
        points,
        destination_points
    )

    corrected = cv2.warpPerspective(
        image,
        matrix,
        (size, size)
    )

    return corrected, matrix
