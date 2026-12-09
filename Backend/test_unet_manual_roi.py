"""Zmierz błąd maksimum U-Net względem ręcznie wskazanego grotu."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from app.services.vision.dart_tip_model import (
    MODEL_PATH, TARGET_SIZE, DartTipModelError, predict_heatmap, resize_model_image,
)


ROI_SIZES = (128, 192, 256, 384, 512)
WINDOW = "Dart-Agnan - reczne oznaczenie grotu"


def crop_at(image, point, size):
    height, width = image.shape[:2]
    x, y = point
    left = min(max(x - size // 2, 0), width - size)
    top = min(max(y - size // 2, 0), height - size)
    return image[top:top + size, left:left + size], (left, top)


def read_image(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Nie udało się odczytać obrazu {path}.")
    if min(image.shape[:2]) < max(ROI_SIZES):
        raise ValueError("Oryginalny obraz musi mieć co najmniej 512 pikseli na krótszym boku.")
    return image


def pick_tip(image):
    height, width = image.shape[:2]
    scale = min(1.0, 1100 / width, 720 / height)
    overview = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    detail = None
    origin = (0, 0)
    tip = None
    zoom = 4

    def redraw():
        display = overview if detail is None else detail.copy()
        if detail is not None and tip is not None:
            point = tuple((coord - offset) * zoom + zoom // 2 for coord, offset in zip(tip, origin))
            draw_marker(display, point, cv2.MARKER_CROSS, (0, 255, 0), 22)
        cv2.imshow(WINDOW, display)

    def on_click(event, x, y, _flags, _data):
        nonlocal detail, origin, tip
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if detail is None:
            original = (int((x + 0.5) * width / overview.shape[1]),
                        int((y + 0.5) * height / overview.shape[0]))
            crop, origin = crop_at(image, original, 160)
            detail = cv2.resize(crop, (160 * zoom, 160 * zoom), interpolation=cv2.INTER_NEAREST)
        else:
            tip = (origin[0] + x // zoom, origin[1] + y // zoom)
        redraw()

    print("Kliknij okolice grotu na zdjęciu, a następnie dokładny grot w powiększeniu.", flush=True)
    print("Enter zatwierdza punkt, R wraca do pełnego kadru, Esc anuluje.", flush=True)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setMouseCallback(WINDOW, on_click)
        redraw()
        while cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
            key = cv2.waitKey(25) & 0xFF
            if key == 27:
                return None
            if key in (ord("r"), ord("R")):
                detail, tip = None, None
                redraw()
            if key in (10, 13) and tip is not None:
                return tip
    finally:
        cv2.destroyAllWindows()
    return None


def save_image(path, image):
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Nie udało się zapisać obrazu {path}.")
    path.write_bytes(encoded.tobytes())


def draw_marker(image, point, marker, color, size):
    cv2.drawMarker(image, point, (0, 0, 0), marker, size, 4)
    cv2.drawMarker(image, point, color, marker, size, 2)


def annotate(image, tip, prediction, caption):
    annotated = image.copy()
    tx, ty = map(round, tip)
    px, py = map(round, prediction)
    cv2.circle(annotated, (px, py), 12, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.circle(annotated, (px, py), 12, (0, 0, 255), 2, cv2.LINE_AA)
    draw_marker(annotated, (tx, ty), cv2.MARKER_CROSS, (0, 255, 0), 15)
    cv2.putText(annotated, caption, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(annotated, caption, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    return annotated


def compare_size(image, tip, size, output):
    crop, (left, top) = crop_at(image, tip, size)
    model_image = resize_model_image(crop)
    heatmap = predict_heatmap(crop)
    # np.argmax selects the global maximum in row-major order, including ties.
    y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    prediction = (left + (x + .5) * size / TARGET_SIZE - .5,
                  top + (y + .5) * size / TARGET_SIZE - .5)
    distance = float(np.hypot(prediction[0] - tip[0], prediction[1] - tip[1]))
    strength = float(heatmap[y, x])
    model_tip = tuple((coord - origin + .5) * TARGET_SIZE / size - .5
                      for coord, origin in zip(tip, (left, top)))
    caption = f"ROI {size} | blad {distance:.2f} px"
    local_overlay = annotate(model_image, model_tip, (x, y), caption)
    original_overlay = annotate(image, tip, prediction, caption)
    cv2.rectangle(original_overlay, (left, top), (left + size - 1, top + size - 1), (255, 210, 0), 2)
    heatmap_preview = cv2.applyColorMap(np.rint(heatmap * 255).astype(np.uint8), cv2.COLORMAP_TURBO)

    directory = output / f"roi-{size}"
    directory.mkdir()
    save_image(directory / "crop.png", crop)
    save_image(directory / "input.png", model_image)
    save_image(directory / "heatmap.png", heatmap_preview)
    save_image(directory / "roi-overlay.png", local_overlay)
    save_image(directory / "original-overlay.png", original_overlay)
    np.save(directory / "heatmap.npy", heatmap, allow_pickle=False)
    result = {
        "roiSize": size,
        "cropXYWH": [left, top, size, size],
        "predictedModelXY": [int(x), int(y)],
        "predictedOriginalXY": [float(value) for value in prediction],
        "peakStrength": strength,
        "errorPixels": distance,
    }
    panel = cv2.vconcat((cv2.resize(local_overlay, (256, 256)), cv2.resize(heatmap_preview, (256, 256))))
    return result, panel


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Oryginalne zdjęcie z lotką")
    parser.add_argument("--tip", type=int, nargs=2, metavar=("X", "Y"),
                        help="Wcześniej wskazany punkt w pikselach oryginału. Bez tej opcji otwiera się okno.")
    parser.add_argument("--output", type=Path, help="Nowy katalog wyników")
    args = parser.parse_args(argv)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output or MODEL_PATH.parent.parent / "vision-debug" / "manual-roi" / timestamp
    if output.exists():
        parser.error(f"Katalog wyników już istnieje: {output}")
    try:
        image = read_image(args.image)
        tip = tuple(args.tip) if args.tip is not None else pick_tip(image)
        if tip is None:
            print("Anulowano oznaczanie grotu.")
            return 0
        height, width = image.shape[:2]
        if not (0 <= tip[0] < width and 0 <= tip[1] < height):
            parser.error("Wskazany grot leży poza zdjęciem.")
        output.mkdir(parents=True)
        results, panels = [], []
        for size in ROI_SIZES:
            result, panel = compare_size(image, tip, size, output)
            results.append(result)
            panels.append(panel)
            print(f"ROI {size:3d} | błąd {result['errorPixels']:7.2f} px | pik {result['peakStrength']:.4f}")
        with MODEL_PATH.open("rb") as file:
            model_hash = hashlib.file_digest(file, "sha256").hexdigest()
        report = {"image": str(args.image.resolve()), "imageSize": [width, height],
                  "manualTipXY": tip, "model": MODEL_PATH.name, "modelSha256": model_hash,
                  "selection": "globalArgmax", "results": results}
        (output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        save_image(output / "comparison.png", cv2.hconcat(panels))
    except (OSError, ValueError, DartTipModelError, cv2.error) as error:
        parser.exit(1, f"Błąd: {error}\n")
    print(output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
