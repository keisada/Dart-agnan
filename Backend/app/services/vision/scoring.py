
import sys
import math
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np


SECTORS = [
    20, 1, 18, 4, 13,
    6, 10, 15, 2, 17,
    3, 19, 7, 16, 8,
    11, 14, 9, 12, 5
]


def detect_ring(mask, cx, cy, radius_min, radius_max):
    height, width = mask.shape

    angles = np.linspace(
        0, 2 * np.pi, 1440, endpoint=False
    )

    radii = np.arange(radius_min, radius_max + 1)
    coverage = []

    for radius in radii:
        xs = np.rint(
            cx + radius * np.cos(angles)
        ).astype(int)

        ys = np.rint(
            cy + radius * np.sin(angles)
        ).astype(int)

        valid = (
            (xs >= 0) & (xs < width) &
            (ys >= 0) & (ys < height)
        )

        if valid.any():
            coverage.append(
                np.mean(mask[ys[valid], xs[valid]] > 0)
            )
        else:
            coverage.append(0.0)

    smoothed = np.convolve(
        coverage,
        np.ones(3) / 3,
        mode="same"
    )

    active = smoothed > 0.40
    runs = []
    start = None

    for index, is_active in enumerate(
        np.r_[active, False]
    ):
        if is_active and start is None:
            start = index

        elif not is_active and start is not None:
            end = index - 1

            if end - start + 1 >= max(
                3, round(width * 0.006)
            ):
                runs.append((start, end))

            start = None

    if not runs:
        raise ValueError(
            "Nie znaleziono kolorowego pierścienia. "
            "Sprawdź zdjęcie, środek tarczy i oświetlenie."
        )

    start, end = max(
        runs,
        key=lambda run: (
            run[1] - run[0] + 1,
            np.mean(
                smoothed[run[0]:run[1] + 1]
            )
        )
    )

    return int(radii[start]), int(radii[end])


def standard_radii(double_outer):
    return {
        "triple_inner": double_outer * 97.0 / 170.0,
        "triple_outer": double_outer * 107.0 / 170.0,
        "double_inner": double_outer * 162.0 / 170.0,
        "double_outer": double_outer,
        "bull_inner": double_outer * 6.35 / 170.0,
        "bull_outer": double_outer * 15.9 / 170.0
    }


def calibrate_rings(image):
    height, width = image.shape[:2]

    if height != width:
        raise ValueError(
            "Podaj kwadratowe, wyprostowane zdjęcie tarczy"
        )

    hsv = cv2.cvtColor(
        image, cv2.COLOR_BGR2HSV
    )

    hue, saturation, value = cv2.split(hsv)

    # Wykrywanie czerwonych i zielonych pól
    red = (hue <= 13) | (hue >= 170)

    green = (
        (hue >= 35) & (hue <= 95)
    )

    colored = (
        (red | green) &
        (saturation >= 85) &
        (value >= 50)
    )

    mask = colored.astype(np.uint8) * 255

    cx = width / 2
    cy = height / 2

    # Wykrywanie pierścienia triple
    triple_inner, triple_outer = detect_ring(
        mask,
        cx,
        cy,
        round(width * 0.18),
        round(width * 0.33)
    )

    # Wykrywanie pierścienia double
    double_inner, double_outer = detect_ring(
        mask,
        cx,
        cy,
        round(width * 0.36),
        round(width * 0.47)
    )

    if not (
        triple_inner < triple_outer <
        double_inner < double_outer
    ):
        raise ValueError(
            "Wykryte pierścienie mają niewłaściwą kolejność"
        )

    radii = standard_radii(double_outer)
    radii.update(triple_inner=triple_inner, triple_outer=triple_outer, double_inner=double_inner)
    return radii


class HitScore(NamedTuple):
    field: str
    sector: int | str
    multiplier: int
    score: int


def score_hit(x, y, center, radii) -> HitScore:
    dx = x - center[0]
    dy = y - center[1]

    distance = math.hypot(dx, dy)

    # Bull 50
    if distance <= radii["bull_inner"]:
        return HitScore("BULL", "BULL", 2, 50)

    # Bull 25
    if distance <= radii["bull_outer"]:
        return HitScore("OUTER BULL", "BULL", 1, 25)

    # Poza punktowanym obszarem
    if distance > radii["double_outer"]:
        return HitScore("MISS", 0, 0, 0)

    # Kąt od góry, zgodnie z ruchem zegara
    angle = (
        math.degrees(math.atan2(dx, -dy)) + 360
    ) % 360

    sector_index = int(
        (angle + 9) // 18
    ) % 20

    sector = SECTORS[sector_index]

    # Double
    if (
        radii["double_inner"] <= distance <=
        radii["double_outer"]
    ):
        return HitScore(f"D{sector}", sector, 2, sector * 2)

    # Triple
    if (
        radii["triple_inner"] <= distance <=
        radii["triple_outer"]
    ):
        return HitScore(f"T{sector}", sector, 3, sector * 3)

    # Single
    return HitScore(f"S{sector}", sector, 1, sector)


def calculate_score(x, y, center, radii):
    hit = score_hit(x, y, center, radii)
    return hit.field, hit.score


def main(image_path):
    # Wczytanie zdjęcia
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Nie można wczytać zdjęcia: {image_path}"
        )

    height, width = image.shape[:2]

    # Automatyczna kalibracja pierścieni
    radii = calibrate_rings(image)

    center = (width / 2, height / 2)
    folder = Path(image_path).parent

    # Obraz z granicami pierścieni
    guides = image.copy()

    guide_colors = {
        "double_inner": (255, 0, 0),
        "double_outer": (255, 0, 0),
        "triple_inner": (0, 255, 255),
        "triple_outer": (0, 255, 255),
        "bull_inner": (0, 255, 0),
        "bull_outer": (0, 255, 0)
    }

    for name, color in guide_colors.items():
        cv2.circle(
            guides,
            (
                round(center[0]),
                round(center[1])
            ),
            round(radii[name]),
            color,
            2
        )

    guides_path = folder / "scoring_guides.jpg"

    if not cv2.imwrite(str(guides_path), guides):
        raise OSError(
            f"Nie udało się zapisać: {guides_path}"
        )

    print("Wykryte promienie:")

    for name, radius in radii.items():
        print(f"{name}: {radius:.1f} px")

    # Wskazywanie trzech trafień
    import matplotlib

    matplotlib.use("TkAgg")

    import matplotlib.pyplot as plt

    rgb = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.imshow(rgb)

    ax.set_title(
        "Kliknij 3 miejsca wbicia grotów"
    )

    points = plt.ginput(3, timeout=0)

    plt.close(fig)

    if len(points) != 3:
        raise ValueError(
            "Musisz zaznaczyć dokładnie 3 trafienia"
        )

    # Obliczanie punktów
    result = image.copy()
    scores = []

    for index, (x, y) in enumerate(
        points, start=1
    ):
        field, score = calculate_score(
            x, y, center, radii
        )

        scores.append((field, score))

        cv2.circle(
            result,
            (round(x), round(y)),
            6,
            (0, 255, 255),
            -1
        )

        cv2.putText(
            result,
            str(index),
            (round(x) + 10, round(y) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        print(
            f"Lotka {index}: {field} = {score} pkt"
        )

    total = sum(
        score for field, score in scores
    )

    print(f"SUMA: {total} pkt")

    # Panel wyników nad zdjęciem
    output = cv2.copyMakeBorder(
        result,
        145,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(30, 30, 30)
    )

    cv2.putText(
        output,
        "DART-AGNAN",
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )

    for index, (field, score) in enumerate(
        scores, start=1
    ):
        cv2.putText(
            output,
            f"Lotka {index}: {field} = {score}",
            (15, 30 + 23 * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

    cv2.putText(
        output,
        f"SUMA: {total} PKT",
        (15, 132),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    # Zapis końcowego zdjęcia
    scored_path = folder / "scored.jpg"

    if not cv2.imwrite(str(scored_path), output):
        raise OSError(
            f"Nie udało się zapisać: {scored_path}"
        )

    print(f"Zapisano: {scored_path}")
    print(f"Zapisano: {guides_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(
            "Użycie: python -m "
            "app.services.vision.scoring "
            "data/normalize.jpg"
        )
        sys.exit(1)

    main(sys.argv[1])
