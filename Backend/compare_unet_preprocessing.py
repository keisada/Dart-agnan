"""Compare three U-Net inputs offline on original before/after vision traces."""

import argparse
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np

from app.services.vision.config import VISION
from app.services.vision.dart_tip_model import (
    MAX_DARTS,
    MIN_CANDIDATE_PEAK,
    MIN_RELIABLE_PEAK,
    MODEL_PATH,
    TARGET_SIZE,
    find_local_peaks,
)
from app.services.vision.registration import project, warp_board
from replay_darts import read_image


VARIANTS = {
    "A": "Homografia + resize",
    "B": "Pelny kadr + resize",
    "C": "Kadr z punktow kalibracji + resize",
}


def frame_path(trace, frame):
    matches = [
        path for path in trace.glob(f"{frame}_input.*")
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]
    if len(matches) != 1:
        raise ValueError(f"{trace}: oczekiwano jednego oryginalnego pliku {frame}_input.")
    return matches[0]


def prepare_variants(image, calibration):
    height, width = image.shape[:2]
    points = np.asarray(calibration["points"], dtype=np.float64)
    homography = np.asarray(calibration["toBoard"], dtype=np.float64)
    board_size = calibration["boardSize"]
    if tuple(calibration["originalShape"]) != image.shape:
        raise ValueError("Wymiary oryginalnej klatki różnią się od kalibracji.")
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Kalibracja wymaga czterech poprawnych punktów.")
    if homography.shape != (3, 3) or not np.isfinite(homography).all():
        raise ValueError("Nieprawidłowa homografia w zapisie diagnostycznym.")
    if board_size != VISION.board_size:
        raise ValueError("Rozmiar tarczy w kalibracji różni się od konfiguracji backendu.")

    left, top = np.maximum(0, np.floor(points.min(axis=0)).astype(int))
    right, bottom = np.minimum((width, height), np.ceil(points.max(axis=0)).astype(int) + 1)
    if left >= right or top >= bottom:
        raise ValueError("Punkty kalibracji nie wyznaczają kadru na zdjęciu.")
    crop = image[top:bottom, left:right]
    uncrop = np.float64([[1, 0, left], [0, 1, top], [0, 0, 1]])
    canonical = warp_board(image, homography, board_size, "calibration").image
    sources = {
        "A": (canonical, np.linalg.inv(homography)),
        "B": (image, np.eye(3)),
        "C": (crop, uncrop),
    }

    for name, (source, to_original) in sources.items():
        sx, sy = source.shape[1] / TARGET_SIZE, source.shape[0] / TARGET_SIZE
        # Map pixel centers back through the resize, then the crop or homography.
        unresize = np.float64([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
        resized = cv2.resize(source, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
        yield name, resized, to_original @ unresize


def save_image(path, image):
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Nie udało się zakodować {path}")
    path.write_bytes(encoded.tobytes())


def mark_candidates(image, candidates):
    overlay = image.copy()
    for candidate in candidates:
        if not candidate["insideOriginal"]:
            continue
        point = tuple(round(value) for value in candidate["originalXY"])
        color = (65, 245, 100) if candidate["meetsStrongPeak"] else (20, 190, 255)
        cv2.drawMarker(overlay, point, (0, 0, 0), cv2.MARKER_CROSS, 24, 5)
        cv2.drawMarker(overlay, point, color, cv2.MARKER_CROSS, 24, 2)
        x = max(0, min(point[0] + 13, image.shape[1] - 112))
        y = max(20, min(point[1] - 13, image.shape[0] - 8))
        label = f"{candidate['rank']}: {candidate['strength']:.3f}"
        cv2.putText(overlay, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(overlay, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return overlay


def compare_variant(model, name, input_bgr, transform, original, directory):
    directory.mkdir()
    rgb = cv2.cvtColor(input_bgr, cv2.COLOR_BGR2RGB)
    tensor = rgb[None].astype(np.float32) / 255.0
    output = np.asarray(model(tensor, training=False))
    if (
        output.shape != (1, TARGET_SIZE, TARGET_SIZE, 1)
        or not np.isfinite(output).all()
        or output.min() < 0
        or output.max() > 1
    ):
        raise ValueError(f"{name}: model zwrócił nieprawidłową heatmapę.")
    heatmap = output[0, :, :, 0]
    peaks = find_local_peaks(heatmap, max_darts=MAX_DARTS + 1)
    original_points = project([(x, y) for x, y, _ in peaks], transform) if peaks else []
    height, width = original.shape[:2]
    candidates = [
        {
            "rank": rank,
            "modelXY": [x, y],
            "originalXY": original_point.tolist(),
            "insideOriginal": bool(0 <= original_point[0] < width and 0 <= original_point[1] < height),
            "strength": strength,
            "meetsStrongPeak": strength >= MIN_RELIABLE_PEAK,
        }
        for rank, ((x, y, strength), original_point) in enumerate(zip(peaks, original_points), start=1)
    ]
    summary = {
        "variant": name,
        "modelToOriginal": transform.tolist(),
        "heatmapMax": float(heatmap.max()),
        "candidates": candidates,
    }
    # Keep one intensity scale across all frames and variants.
    heatmap_color = cv2.applyColorMap(np.rint(heatmap * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    overlay = mark_candidates(original, candidates)
    save_image(directory / "input.png", input_bgr)
    save_image(directory / "heatmap.png", heatmap_color)
    save_image(directory / "candidates.png", overlay)
    np.save(directory / "input.npy", tensor)
    np.save(directory / "heatmap.npy", heatmap)
    (directory / "candidates.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, (input_bgr, heatmap_color, overlay)


def comparison_panel(name, summary, images):
    panel = np.full((870, 320, 3), 27, dtype=np.uint8)
    labels = ("Wejscie U-Net", "Heatmapa [0, 1]", "Kandydaci na oryginale")
    title = f"{name} | {VARIANTS[name]}"
    caption = f"Maks. {summary['heatmapMax']:.4f} | piki: {len(summary['candidates'])}"
    cv2.putText(panel, title, (9, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250, 250, 250), 1, cv2.LINE_AA)
    cv2.putText(panel, caption, (9, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
    for top, label, image in zip((60, 332, 604), labels, images):
        cv2.putText(panel, label, (9, top + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 230, 230), 1, cv2.LINE_AA)
        height, width = image.shape[:2]
        scale = min(304 / width, 244 / height)
        resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        h, w = resized.shape[:2]
        left, y = (320 - w) // 2, top + 18 + (244 - h) // 2
        panel[y:y + h, left:left + w] = resized
    return panel


def compare_frame(model, trace, frame, calibration, output):
    source = frame_path(trace, frame)
    original = read_image(source)
    directory = output / trace.name / frame
    directory.mkdir(parents=True)
    report = {
        "source": str(source.resolve()),
        "sourceSha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "originalShape": list(original.shape),
        "variants": {},
    }
    panels = []
    for name, input_bgr, transform in prepare_variants(original, calibration):
        summary, images = compare_variant(model, name, input_bgr, transform, original, directory / name)
        report["variants"][name] = summary
        panels.append(comparison_panel(name, summary, images))
    save_image(directory / "comparison.jpg", cv2.hconcat(panels))
    (directory / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return directory.relative_to(output).as_posix()


def write_index(output, frames):
    sections = []
    for frame in frames:
        url = html.escape(frame, quote=True)
        links = " · ".join(f'<a href="{url}/{name}/candidates.png">{name} na oryginale</a>' for name in VARIANTS)
        sections.append(
            f'<section><h2>{url}</h2><p>{links} · <a href="{url}/report.json">Dane JSON</a></p>'
            f'<a href="{url}/comparison.jpg"><img loading="lazy" src="{url}/comparison.jpg" '
            'width="960" height="870" alt="Porównanie wariantów A, B i C"></a></section>'
        )
    (output / "index.html").write_text(
        '<!doctype html><html lang="pl"><meta charset="utf-8"><title>Porównanie wejść U-Net</title>'
        '<style>body{max-width:980px;margin:2rem auto;padding:0 1rem;font:16px system-ui}'
        'img{max-width:100%;height:auto}section{margin:2rem 0}h2{font-size:1.1rem}</style>'
        '<h1>Porównanie wejść U-Net</h1>'
        '<p>A stosuje zapisaną homografię, B skaluje cały kadr, C skaluje prostokąt '
        'wyznaczony przez cztery punkty kalibracji. Heatmapy mają wspólną skalę 0–1. '
        'Zielone znaczniki spełniają istniejący próg silnego piku. Żółte oznaczają słabsze piki. '
        'Pozycje i siły odpowiedzi służą do ręcznej oceny.</p>'
        + "\n".join(sections),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=MODEL_PATH.parent.parent / "vision-debug")
    parser.add_argument("--output", type=Path, required=True, help="Nowy katalog wyników")
    parser.add_argument("--frames", choices=("before", "after", "both"), default="both")
    args = parser.parse_args()
    calibrations = sorted(args.traces.glob("*/calibration.json"))
    if not calibrations:
        parser.error(f"Brak katalogów z kalibracją w {args.traces}.")
    if args.output.exists():
        parser.error(f"Katalog wyników już istnieje: {args.output}.")

    from tensorflow.keras.models import load_model

    model = load_model(MODEL_PATH, compile=False)
    args.output.mkdir(parents=True)
    frames = ("before", "after") if args.frames == "both" else (args.frames,)
    results = []
    for path in calibrations:
        calibration = json.loads(path.read_text(encoding="utf-8"))
        for frame in frames:
            relative = compare_frame(model, path.parent, frame, calibration, args.output)
            results.append(relative)
            print(f"[{len(results)}/{len(calibrations) * len(frames)}] {relative}", flush=True)

    with MODEL_PATH.open("rb") as file:
        model_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    experiment = {
        "model": MODEL_PATH.name,
        "modelSha256": model_sha256,
        "minCandidatePeak": MIN_CANDIDATE_PEAK,
        "minReliablePeak": MIN_RELIABLE_PEAK,
        "maxReportedPeaks": MAX_DARTS + 1,
        "frames": results,
    }
    (args.output / "experiment.json").write_text(json.dumps(experiment, indent=2), encoding="utf-8")
    write_index(args.output, results)
    print(args.output / "index.html")


if __name__ == "__main__":
    main()
