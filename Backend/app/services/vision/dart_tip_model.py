from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Literal

import cv2
import numpy as np

from app.services.vision.config import VISION


MODEL_PATH = Path(__file__).resolve().parents[3] / "dart_unet_model.keras"
TARGET_SIZE = VISION.model_size
MAX_DARTS = 3
MIN_CANDIDATE_PEAK = 0.02
# The training Dice metric binarizes predictions at 0.30. This is a heuristic.
MIN_RELIABLE_PEAK = VISION.strong_peak

_model = None
_model_lock = Lock()


class DartTipModelError(RuntimeError):
    pass


DartPeak = tuple[int, int, float]


@dataclass(frozen=True)
class DartTipPrediction:
    status: Literal["detected", "noDarts", "uncertain"]
    peaks: tuple[DartPeak, ...] = ()
    reason: str | None = None


def find_local_peaks(
    heatmap, min_val=MIN_CANDIDATE_PEAK, min_dist=15, max_darts=MAX_DARTS, *, candidate_mask=None
):
    if float(np.max(heatmap)) < min_val:
        return []

    kernel = np.ones((7, 7), dtype=np.uint8)
    dilated = cv2.dilate(heatmap.astype(np.float32), kernel)
    maxima = (heatmap == dilated) & (heatmap >= min_val)
    if candidate_mask is not None:
        maxima &= candidate_mask
    peak_ys, peak_xs = np.where(maxima)
    strengths = heatmap[peak_ys, peak_xs]
    if strengths.size == 0:
        return []

    threshold = float(strengths.max()) * 0.25
    candidates = [
        (int(x), int(y), float(strength))
        for x, y, strength in zip(peak_xs, peak_ys, strengths)
        if strength >= threshold
    ]
    candidates.sort(key=lambda candidate: candidate[2], reverse=True)

    selected = []
    for x, y, value in candidates:
        if any(np.hypot(x - px, y - py) < min_dist for px, py, _ in selected):
            continue
        selected.append((x, y, value))
        if len(selected) >= max_darts:
            break

    return selected


def interpret_heatmap(heatmap: np.ndarray, valid: np.ndarray | None = None) -> DartTipPrediction:
    visible = heatmap if valid is None else heatmap[valid]
    if visible.size == 0:
        return DartTipPrediction("uncertain", reason="noUsablePixels")

    strongest = float(visible.max())
    if strongest < MIN_CANDIDATE_PEAK:
        return DartTipPrediction("noDarts")
    if strongest - float(visible.min()) < MIN_CANDIDATE_PEAK:
        return DartTipPrediction("uncertain", reason="flatHeatmap")

    masked_heatmap = heatmap if valid is None else np.where(valid, heatmap, 0.0)
    candidates = find_local_peaks(masked_heatmap, max_darts=MAX_DARTS + 1)
    accepted = tuple(peak for peak in candidates if peak[2] >= MIN_RELIABLE_PEAK)

    if len(accepted) > MAX_DARTS:
        return DartTipPrediction("uncertain", reason="tooManyPeaks")
    if len(accepted) < len(candidates):
        return DartTipPrediction("uncertain", peaks=accepted, reason="weakPeaks")

    return DartTipPrediction("detected", peaks=accepted)


def predict_heatmap(image: np.ndarray) -> np.ndarray:
    global _model

    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("Model wymaga niepustego obrazu BGR z trzema kanałami uint8")

    resized = cv2.resize(image, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    inputs = rgb[np.newaxis].astype(np.float32) / 255.0

    # Keep one model per worker and limit simultaneous inference memory use.
    with _model_lock:
        if _model is None:
            try:
                from tensorflow.keras.models import load_model

                _model = load_model(MODEL_PATH, compile=False)
            except Exception as error:
                raise DartTipModelError("Nie udało się wczytać modelu grotów lotek") from error

        try:
            output = np.asarray(_model(inputs, training=False))
        except Exception as error:
            raise DartTipModelError("Nie udało się uruchomić modelu grotów lotek") from error

    if (
        output.shape != (1, TARGET_SIZE, TARGET_SIZE, 1)
        or not np.isfinite(output).all()
        or output.min() < 0.0
        or output.max() > 1.0
    ):
        raise DartTipModelError("Model zwrócił nieprawidłową mapę grotów lotek")

    return output[0, :, :, 0]
