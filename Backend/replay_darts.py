"""Replay image pairs, image bursts or a stationary-camera video without the API."""

import argparse
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from app.services.analysis_service import check_empty_board, score_throw
from app.services.vision.config import VISION
from app.services.vision.diagnostics import VisionTrace
from app.services.vision.perspective import calibration_matrix


def read_image(path):
    image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Nie udało się odczytać obrazu {path}")
    return image


def load_calibration(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    width, height = data["imageWidth"], data["imageHeight"]
    points = data["points"]
    points = [[item["x"], item["y"]] if isinstance(item, dict) else item for item in points]
    return points, (height, width), calibration_matrix(points, width, height)


def _signature(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (128, 96), interpolation=cv2.INTER_AREA).astype(np.int16)


def _difference(first, second):
    change = first - second
    return float(np.mean(np.abs(change - np.median(change)) >= VISION.video_luma_delta))


def replay_video(path, calibration, reference=None, sample_ms=150, debug_directory=None):
    points, dimensions, matrix = calibration
    stream = cv2.VideoCapture(str(path))
    if not stream.isOpened():
        raise ValueError(f"Nie udało się otworzyć wideo {path}")

    try:
        fps = stream.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Nie udało się odczytać liczby klatek na sekundę")
        step = max(1, round(fps * sample_ms / 1000))
        window = deque(maxlen=VISION.max_batch_frames)
        baseline = reference
        baseline_signature = _signature(reference) if reference is not None else None
        hits = []
        last_scan = -float("inf")
        frame_number = -1
        while True:
            ok, frame = stream.read()
            if not ok:
                break
            frame_number += 1
            if frame_number % step:
                continue
            if frame.shape[:2] != dimensions:
                raise ValueError("Rozdzielczość klatki wideo różni się od kalibracji")
            signature = _signature(frame)
            if baseline is None:
                reference = baseline = frame
                baseline_signature = signature
                continue
            if window and _difference(window[0][1], signature) >= VISION.video_motion_fraction:
                window.clear()
            window.append((frame, signature))
            if len(window) < VISION.max_batch_frames:
                continue
            timestamp = frame_number / fps
            waiting_for_clear = len(hits) == 3
            if timestamp - last_scan < 0.5 or (
                not waiting_for_clear and _difference(baseline_signature, signature) < VISION.video_new_change
                and timestamp - last_scan < 3
            ):
                continue
            last_scan = timestamp
            if waiting_for_clear:
                result = check_empty_board(
                    reference, frame, matrix=matrix, trace=VisionTrace.create(debug_directory),
                )
                event = "checkClear"
                if result["boardStatus"] == "empty":
                    hits.clear()
                    baseline, baseline_signature = frame, signature
                    window.clear()
                    event = "boardCleared"
                yield {"time": timestamp, "event": event, **result}
                continue

            result = score_throw(
                baseline, frame, points, reference,
                matrix=matrix, additional_frames=[item[0] for item in list(window)[:-1]],
                debug_directory=debug_directory,
            )
            event = "analysis"
            if result["detectionReason"] == "cameraMoved":
                yield {"time": timestamp, "event": "recalibration", **result}
                return
            if result["detected"]:
                hit = result["hit"]
                repeated = any(np.hypot(hit["x"] - old["x"], hit["y"] - old["y"]) <= VISION.duplicate_radius_px for old in hits)
                event = "duplicate" if repeated else "dart"
                if not repeated:
                    hits.append(hit)
                    baseline, baseline_signature = frame, signature
                    window.clear()
            yield {"time": timestamp, "event": event, "dartsInTurn": len(hits), **result}
    finally:
        stream.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, help="Plik JSON zapisany przez /api/calibrate")
    parser.add_argument("--reference", help="Oryginalny obraz pustej tarczy z kalibracji")
    parser.add_argument("--before", help="Obraz tarczy przed rzutem")
    parser.add_argument("--after", action="append", help="Klatki po rzucie, kolejno od najstarszej")
    parser.add_argument("--video", help="Plik MP4. Przy braku --reference pierwsza klatka musi przedstawiać pustą tarczę")
    parser.add_argument("--sample-ms", type=int, default=150)
    parser.add_argument("--debug-dir")
    args = parser.parse_args(argv)
    if args.sample_ms <= 0 or bool(args.video) == bool(args.before and args.after):
        parser.error("Podaj --video albo --before i co najmniej jedną --after, oraz dodatnie --sample-ms.")

    calibration = load_calibration(args.calibration)
    points, dimensions, matrix = calibration
    reference = read_image(args.reference) if args.reference else None
    if reference is not None and reference.shape[:2] != dimensions:
        parser.error("Rozdzielczość obrazu referencyjnego różni się od kalibracji.")
    if args.video:
        for result in replay_video(args.video, calibration, reference, args.sample_ms, args.debug_dir):
            print(json.dumps(result, ensure_ascii=False))
    else:
        before = read_image(args.before)
        after = [read_image(path) for path in args.after]
        if before.shape[:2] != dimensions:
            parser.error("Rozdzielczość obrazu przed rzutem różni się od kalibracji.")
        result = score_throw(before, after[-1], points, reference, matrix=matrix,
                             additional_frames=after[:-1], debug_directory=args.debug_dir)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
