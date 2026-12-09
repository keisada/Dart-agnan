"""Compare full-frame U-Net input with local crops on recorded throws."""

import argparse
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np

from app.services.analysis_service import _registered_difference
from app.services.vision.config import VISION
from app.services.vision.dart_detector import ImageAlignmentError
from app.services.vision.dart_geometry import describe_dart_shape
from app.services.vision.dart_tip_model import (
    MAX_DARTS, MIN_RELIABLE_PEAK, MODEL_PATH, TARGET_SIZE, find_local_peaks,
    predict_heatmap, resize_model_image,
)
from app.services.vision.diagnostics import VisionTrace
from app.services.vision.perspective import resize_matrix
from app.services.vision.registration import board_mask, project, warp_board
from app.services.vision.scoring import score_hit, standard_radii
from replay_darts import read_image


ROI_SIZES = (512, 384, 256)
MIN_MARGIN = 32


def original_path(case, role):
    files = sorted(path for path in case.glob(f"{role}_input.*") if path.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if len(files) > 1:
        raise ValueError(f"Niejednoznaczna klatka {role} w {case}")
    return files[0] if files else None


def save_image(path, image):
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Nie udało się zakodować obrazu {path}")
    path.write_bytes(encoded.tobytes())


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def proposal_regions(novel, evidence, grid_to_image, board_size, limit):
    # High-contrast interiors seed regions. Use the regular mask near each
    # seed to retain weaker pixels belonging to the shaft or tip.
    core = np.where((novel > 0) & (evidence >= 2 * VISION.difference_threshold), 255, 0).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(core, connectivity=8)
    energy = np.bincount(labels.ravel(), weights=evidence.ravel(), minlength=count)
    candidates = sorted(range(1, count), key=lambda label: -energy[label])
    radius = VISION.peak_change_radius
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    regions = []
    for label in candidates:
        if stats[label, cv2.CC_STAT_AREA] < VISION.min_component_area:
            continue
        neighborhood = cv2.dilate((labels == label).astype(np.uint8), kernel) > 0
        component = np.where(neighborhood, novel, 0).astype(np.uint8)
        shape = describe_dart_shape(component, evidence, TARGET_SIZE * VISION.double_radius_ratio)
        if shape is not None and shape.tip is not None:
            anchor = shape.tip
            method = "shapeTip"
        elif shape is not None:
            anchor = shape.endpoints.mean(axis=0)
            method = "axisMidpoint"
        else:
            anchor = centroids[label]
            method = "componentCentroid"
        original_anchor = project(anchor, grid_to_image)[0]
        if any(np.linalg.norm(original_anchor - region["anchorOriginal"]) < 2 * MIN_MARGIN for region in regions):
            continue
        y, x = np.where(component > 0)
        if not len(x):
            continue
        support = project(np.column_stack((x, y)), grid_to_image)
        regions.append({
            "anchorOriginal": original_anchor.tolist(),
            "anchorBoard": project(anchor, resize_matrix((TARGET_SIZE, TARGET_SIZE), (board_size, board_size)))[0].tolist(),
            "anchorMethod": method,
            "supportBoundsOriginal": [*support.min(axis=0).tolist(), *support.max(axis=0).tolist()],
            "differenceEnergy": float(energy[label]),
        })
        if len(regions) == limit:
            break
    return regions


def crop_at(image, center, size):
    height, width = image.shape[:2]
    if min(width, height) < size:
        raise ValueError(f"Klatka jest mniejsza niż wycinek {size}×{size}")
    x, y = np.clip(np.rint(np.asarray(center) - (size - 1) / 2).astype(int), (0, 0), (width - size, height - size))
    bounds = (int(x), int(y), size, size)
    return image[y:y + size, x:x + size], bounds


def run_variant(source, bounds, original, to_board, board_size, distance, directory, anchor=None):
    directory.mkdir()
    left, top, width, height = bounds
    to_original = (
        np.float64([[1, 0, left], [0, 1, top], [0, 0, 1]])
        @ resize_matrix((TARGET_SIZE, TARGET_SIZE), (width, height))
    )
    to_grid = resize_matrix((board_size, board_size), (TARGET_SIZE, TARGET_SIZE)) @ to_board
    input_image = resize_model_image(source)
    heatmap = predict_heatmap(source)
    visual = original.copy()
    if anchor is not None:
        cv2.rectangle(visual, (left, top), (left + width - 1, top + height - 1), (255, 220, 40), 2)
        cv2.drawMarker(visual, tuple(np.rint(anchor).astype(int)), (255, 220, 40), cv2.MARKER_TILTED_CROSS, 24, 2)
        save_image(directory / "crop.png", source)
    candidates = []
    for rank, (x, y, strength) in enumerate(find_local_peaks(heatmap, max_darts=MAX_DARTS + 1), 1):
        image_point = project((x, y), to_original)[0]
        board_point = project(image_point, to_board)[0]
        col, row = np.rint(project(image_point, to_grid)[0]).astype(int)
        distance_px = (
            float(distance[row, col]) if 0 <= row < TARGET_SIZE and 0 <= col < TARGET_SIZE else None
        )
        field = score_hit(*board_point, (board_size / 2, board_size / 2),
                          standard_radii(board_size * VISION.double_radius_ratio))
        strong = strength >= MIN_RELIABLE_PEAK
        candidates.append({
            "modelXY": [x, y], "originalXY": image_point.tolist(), "boardXY": board_point.tolist(),
            "strength": strength, "strongPeak": strong, "field": field.field, "score": field.score,
            "distanceToDifferenceOnGrid": distance_px,
        })
        pixel = tuple(np.rint(image_point).astype(int))
        color = (60, 240, 100) if strong else (40, 190, 255)
        cv2.drawMarker(visual, pixel, (0, 0, 0), cv2.MARKER_CROSS, 23, 5)
        cv2.drawMarker(visual, pixel, color, cv2.MARKER_CROSS, 23, 2)
        label = f"{rank} {strength:.3f} {field.field}"
        origin = (max(0, min(pixel[0] + 14, original.shape[1] - 190)), max(22, pixel[1] - 13))
        cv2.putText(visual, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(visual, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .65, color, 1, cv2.LINE_AA)
    report = {
        "cropXYWH": bounds, "modelToOriginal": to_original.tolist(),
        "heatmapMax": float(heatmap.max()), "candidates": candidates,
    }
    if anchor is not None:
        ax, ay = anchor
        report["anchorMarginPx"] = float(min(ax - left, left + width - 1 - ax, ay - top, top + height - 1 - ay))
        report["meetsAnchorMargin"] = report["anchorMarginPx"] >= MIN_MARGIN
    save_image(directory / "input.png", input_image)
    save_image(directory / "heatmap.png", cv2.applyColorMap(np.rint(heatmap * 255).astype(np.uint8), cv2.COLORMAP_TURBO))
    save_image(directory / "candidates.png", visual)
    np.save(directory / "heatmap.npy", heatmap, allow_pickle=False)
    write_json(directory / "candidates.json", report)
    return report


def compare_case(case, output, limit):
    before_path, after_path = (original_path(case, role) for role in ("before", "after"))
    if before_path is None or after_path is None:
        raise ValueError("Brak oryginalnej pary before/after")
    calibration = json.loads((case / "calibration.json").read_text(encoding="utf-8"))
    before, after = read_image(before_path), read_image(after_path)
    reference_path = original_path(case, "reference")
    reference = before if reference_path is None else read_image(reference_path)
    if not before.shape == after.shape == reference.shape == tuple(calibration["originalShape"]):
        raise ValueError("Rozdzielczości klatek różnią się od kalibracji")
    size = int(calibration["boardSize"])
    matrix = np.asarray(calibration["toBoard"], dtype=np.float64)
    region = board_mask(size)
    canonical = warp_board(reference, matrix, size, "calibration")
    trace = VisionTrace(output)
    baseline = canonical
    old = None
    if not np.array_equal(before, reference):
        baseline, old = _registered_difference(reference, canonical, before, region, trace, "before")
        if old is None:
            raise ImageAlignmentError("Brak wspólnego obszaru obrazu referencyjnego i before")
    registered, difference = _registered_difference(before, baseline, after, region, trace, "after", retry_fraction=0)
    if difference is None:
        raise ImageAlignmentError("Brak wspólnego obszaru obrazów before i after")
    _, changed, evidence = difference
    novel = changed.copy()
    if old is not None:
        side = 2 * VISION.old_edge_radius + 1
        existing = cv2.dilate(old[1], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side)))
        novel[existing > 0] = 0
    save_image(output / "changed.png", changed)
    save_image(output / "novel.png", novel)
    save_image(output / "difference.png", evidence)
    save_image(output / "aligned-after.png", registered.image)

    grid_to_image = np.linalg.inv(registered.to_board) @ resize_matrix(
        (TARGET_SIZE, TARGET_SIZE), (size, size),
    )
    proposals = proposal_regions(novel, evidence, grid_to_image, size, limit)
    distance = cv2.distanceTransform((novel == 0).astype(np.uint8), cv2.DIST_L2, 5)
    height, width = after.shape[:2]
    baseline_report = run_variant(after, (0, 0, width, height), after, registered.to_board,
                                  size, distance, output / "B")
    for index, proposal in enumerate(proposals, 1):
        directory = output / f"region-{index}"
        directory.mkdir()
        proposal["folder"] = directory.name
        proposal["variants"] = {}
        anchor = proposal["anchorOriginal"]
        for side in ROI_SIZES:
            crop, bounds = crop_at(after, anchor, side)
            proposal["variants"][f"ROI{side}"] = run_variant(
                crop, bounds, after, registered.to_board, size, distance, directory / f"ROI{side}", anchor,
            )
    return {
        "case": case.name, "source": str(after_path.resolve()), "originalSize": [width, height],
        "status": "compared" if proposals else "noDifferenceRegion",
        "alignment": registered.alignment, "originalToBoard": registered.to_board.tolist(),
        "B": baseline_report, "regions": proposals,
    }


def write_index(output, results):
    sections = []
    for report in results:
        case = html.escape(report["case"], quote=True)
        title = f'<h2 id="{case}">{case}</h2><p><a href="{case}/report.json">Dane i transformacje</a></p>'
        if "B" not in report:
            sections.append(title + f'<p>{html.escape(report["reason"])}</p>')
            continue
        sections.append(title + f'<p><a href="{case}/novel.png">Maska nowych zmian</a> · '
                        f'<a href="{case}/B/candidates.png">B na oryginale</a></p>')
        for proposal in report["regions"]:
            variants = [("B · pełny kadr", f"{case}/B", report["B"])]
            variants.extend((name, f'{case}/{proposal["folder"]}/{name}', variant)
                            for name, variant in proposal["variants"].items())
            sections.append(f'<h3>{proposal["folder"]} · {proposal["anchorMethod"]}</h3><div class="grid">')
            for name, url, variant in variants:
                sections.append(
                    f'<figure><figcaption>{name} · max {variant["heatmapMax"]:.3f}</figcaption>'
                    f'<a href="{url}/input.png"><img loading="lazy" src="{url}/input.png" alt="Wejście modelu"></a>'
                    f'<a href="{url}/heatmap.png"><img loading="lazy" src="{url}/heatmap.png" alt="Heatmapa"></a>'
                    f'<a href="{url}/candidates.png"><img loading="lazy" src="{url}/candidates.png" '
                    'alt="Kandydaci na oryginalnym zdjęciu"></a></figure>'
                )
            sections.append("</div>")
    (output / "index.html").write_text(
        '<!doctype html><html lang="pl"><meta charset="utf-8"><title>U-Net · porównanie ROI</title>'
        '<style>body{max-width:1180px;margin:2rem auto;padding:0 1rem;font:16px system-ui}'
        '.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1rem}'
        'figure{margin:0}img{width:100%;height:auto;display:block;margin:.5rem 0}h2{font-size:1.1rem}</style>'
        '<h1>U-Net · pełny kadr i wycinki ROI</h1>'
        '<p>W każdej kolumnie są kolejno wejście modelu, heatmapa w tej samej skali 0–1 '
        'i kandydaci na oryginalnym zdjęciu. Niebieski krzyż oznacza środek zainteresowania z maski różnicowej. '
        'Zielone piki mają siłę co najmniej 0,30. Współrzędne oraz proponowane pola służą do ręcznej oceny.</p>'
        + "\n".join(sections),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=MODEL_PATH.parent.parent / "vision-debug")
    parser.add_argument("--output", type=Path, required=True, help="Nowy katalog wyników")
    parser.add_argument("--regions", type=int, default=2, help="Maksymalna liczba obszarów różnicy na parę")
    args = parser.parse_args()
    cases = sorted(path.parent for path in args.traces.glob("*/calibration.json"))
    if not cases or args.regions < 1:
        parser.error("Podaj katalog z parami diagnostycznymi i dodatnią liczbę obszarów.")
    if args.output.exists():
        parser.error(f"Katalog wyników już istnieje: {args.output}")
    args.output.mkdir(parents=True)
    results = []
    for case in cases:
        directory = args.output / case.name
        directory.mkdir()
        try:
            report = compare_case(case, directory, args.regions)
        except (ImageAlignmentError, ValueError) as error:
            report = {"case": case.name, "status": "skipped", "reason": str(error)}
        write_json(directory / "report.json", report)
        results.append(report)
        print(f'{case.name}: {report["status"]}', flush=True)
    with MODEL_PATH.open("rb") as file:
        model_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    write_json(args.output / "summary.json", {"modelSha256": model_sha256, "cases": results})
    write_index(args.output, results)
    print(args.output / "index.html")
    return 0 if any(report["regions"] for report in results if "regions" in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
