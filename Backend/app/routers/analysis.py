
import json
import logging
import os
from pathlib import Path
from functools import partial
from typing import Literal
from uuid import UUID, uuid4

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.services.analysis_service import analyze_board, check_empty_board, score_throw
from app.services.vision.config import VISION
from app.services.vision.dart_tip_model import DartTipModelError
from app.services.vision.diagnostics import VisionTrace
from app.services.vision.perspective import calibration_matrix


router = APIRouter(
    prefix="/api",
    tags=["Analysis"]
)
logger = logging.getLogger(__name__)

MAX_SIZE = 15 * 1024 * 1024
ALLOWED = {"image/jpeg", "image/png"}

CALIBRATION_DIR = Path(os.getenv(
    "DART_CALIBRATION_DIR", Path(__file__).resolve().parents[2] / "data" / "calibrations",
))


class CalibrationPoint(BaseModel):
    x: float
    y: float


class CalibrationRequest(BaseModel):
    imageWidth: int = Field(gt=0)
    imageHeight: int = Field(gt=0)
    points: list[CalibrationPoint] = Field(
        min_length=4,
        max_length=4,
        description=(
            "Środki sektorów na zewnętrznej krawędzi pierścienia double, "
            "w kolejności 20, 6, 3, 11."
        )
    )
    cameraFrame: str | None = Field(default=None, max_length=400)


class ThrowScoreResponse(BaseModel):
    success: bool
    calibrationId: str
    detected: bool
    detectionStatus: Literal["detected", "noNewDart", "uncertain"]
    detectionReason: str | None
    field: str | None
    sector: int | Literal["BULL"] | None
    multiplier: int | None
    score: int | None
    hit: CalibrationPoint | None
    imageHit: CalibrationPoint | None
    peakStrength: float | None
    tipSource: Literal["model", "geometry"] | None = None
    confidence: float | None = None
    candidates: list[dict] = Field(default_factory=list)
    framesAnalyzed: int = 1
    confirmedFrames: int = 0


class BoardClearResponse(BaseModel):
    success: bool
    calibrationId: str
    boardStatus: Literal["empty", "occupied", "uncertain"]
    reason: str


@router.post("/calibrate")
async def calibrate_board(data: CalibrationRequest):
    points = np.array(
        [[point.x, point.y] for point in data.points],
        dtype=np.float32
    )

    try:
        matrix = calibration_matrix(points, data.imageWidth, data.imageHeight)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    calibration_id = uuid4().hex

    calibration_data = {
        "calibrationId": calibration_id,
        "imageWidth": data.imageWidth,
        "imageHeight": data.imageHeight,
        "points": points.tolist(),
        "boardSize": VISION.board_size,
        "toBoard": matrix.tolist(),
        "cameraFrame": data.cameraFrame,
    }

    CALIBRATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = CALIBRATION_DIR / f"{calibration_id}.json"

    path.write_text(
        json.dumps(calibration_data, indent=2),
        encoding="utf-8"
    )

    return {
        "success": True,
        "message": "Kalibracja została zapisana",
        "calibrationId": calibration_id
    }


async def _read_image(file: UploadFile, trace=None, label=None) -> np.ndarray:
    try:
        if file.content_type not in ALLOWED:
            raise HTTPException(
                status_code=415,
                detail="Dozwolone formaty: JPG i PNG"
            )
        contents = await file.read(MAX_SIZE + 1)
    finally:
        await file.close()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Brak zdjęcia"
        )

    if len(contents) > MAX_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Rozmiar zdjęcia przekracza 15 MB"
        )

    if trace is not None and label is not None:
        await run_in_threadpool(trace.upload, label, contents, file.content_type)

    image_array = np.frombuffer(
        contents,
        dtype=np.uint8
    )

    try:
        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )
    except cv2.error:
        image = None

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Nie udało się odczytać zdjęcia"
        )

    return image


def _load_calibration(calibration_id: str):
    try:
        calibration_id = UUID(calibration_id).hex
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Nieprawidłowy calibrationId"
        )

    path = CALIBRATION_DIR / f"{calibration_id}.json"

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Nie znaleziono kalibracji"
        )

    try:
        calibration = json.loads(
            path.read_text(encoding="utf-8")
        )

        points = calibration["points"]
        calibration_width = calibration["imageWidth"]
        calibration_height = calibration["imageHeight"]
        stored = calibration.get("toBoard")
        if stored is not None and calibration.get("boardSize") == VISION.board_size:
            matrix = np.asarray(stored, dtype=np.float64)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
                raise ValueError("Nieprawidłowa homografia")
        else:
            matrix = calibration_matrix(points, calibration_width, calibration_height)

    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(
            status_code=500,
            detail="Nie udało się odczytać kalibracji"
        )

    return calibration_id, points, (calibration_width, calibration_height), matrix, calibration.get("cameraFrame")


def _validate_resolution(image: np.ndarray, calibration_size: tuple[int, int], label="frame") -> None:
    height, width = image.shape[:2]
    if (width, height) != calibration_size:
        logger.warning("Rozdzielczość %s: oczekiwano %s, otrzymano %s", label, calibration_size, (width, height))
        raise HTTPException(
            status_code=400,
            detail="Rozdzielczość zdjęcia nie zgadza się z kalibracją"
        )


def _camera_geometry(source):
    geometry = {}
    for token in (source or "").split(";"):
        key, _, value = token.partition("=")
        key, value = key.strip(), value.strip()
        if not value or key not in {"lens", "raw", "rotation", "crop", "zoom"}:
            continue
        try:
            if key == "rotation":
                value = int(value) % 360
            elif key == "zoom":
                value = float(value)
            elif key in {"raw", "crop"}:
                value = "".join(value.lower().split())
        except ValueError:
            pass
        geometry[key] = value
    return geometry


def _validate_camera(expected, received):
    first, second = _camera_geometry(expected), _camera_geometry(received)
    # Older clients may omit metadata. The uploaded pixel dimensions are checked separately.
    differences = [f"{key}: oczekiwano {value}, otrzymano {second[key]}"
                   for key, value in first.items() if key in second and second[key] != value]
    if differences:
        detail = "; ".join(differences)
        logger.warning("Geometria kamery: %s", detail)
        raise HTTPException(status_code=409, detail=f"Klatka ma inną geometrię kamery ({detail}).")


def _native_json_values(value):
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _native_json_values(value.tolist())
    if isinstance(value, dict):
        return {key: _native_json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native_json_values(item) for item in value]
    return value


async def _run_analysis(operation, *args) -> dict:
    try:
        result = await run_in_threadpool(operation, *args)
        # Candidate dictionaries have no nested field types to coerce NumPy scalars.
        return _native_json_values(result)
    except DartTipModelError as error:
        logger.exception("Błąd modelu grotów lotek")
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (ValueError, cv2.error) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


@router.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    calibrationId: str = Form(...)
):
    """Policz punkty ze zdjęcia wykonanego z tej samej pozycji co kalibracja.

    `impact` jest w pikselach zdjęcia, a `normalizedImpact` w pikselach wyprostowanej
    tarczy. Elementy `darts` są uporządkowane według siły pików modelu.

    `detectionStatus` przyjmuje `detected`, `noDarts` lub `uncertain`. Przy wyniku
    `uncertain` pole `detectionReason` opisuje przyczynę, a `totalScore` ma wartość `null`.
    """
    image = await _read_image(file)
    calibration_id, points, size, matrix, _ = _load_calibration(calibrationId)
    _validate_resolution(image, size)
    result = await _run_analysis(partial(analyze_board, matrix=matrix), image, points)
    height, width = image.shape[:2]

    return {
        "success": True,
        "calibrationId": calibration_id,
        "image": {
            "width": width,
            "height": height
        },
        "analysisStatus": "completed",
        **result
    }


@router.post("/check-clear", response_model=BoardClearResponse)
async def check_board_clear(
    reference: UploadFile = File(..., description="Oryginalne zdjęcie pustej tarczy z kalibracji"),
    current: UploadFile = File(...),
    calibrationId: str = Form(...),
    cameraFrame: str | None = Form(None, max_length=400),
):
    trace = VisionTrace.create()
    empty_image = await _read_image(reference, trace, "reference_input")
    current_image = await _read_image(current, trace, "current_input")
    calibration_id, _, size, matrix, source = _load_calibration(calibrationId)
    _validate_resolution(empty_image, size, "reference")
    _validate_resolution(current_image, size, "current")
    _validate_camera(source, cameraFrame)
    operation = partial(check_empty_board, matrix=matrix, trace=trace)
    result = await _run_analysis(operation, empty_image, current_image)
    return {"success": True, "calibrationId": calibration_id, **result}


@router.post("/score", response_model=ThrowScoreResponse)
async def score_single_throw(
    before: UploadFile = File(..., description="Zdjęcie tarczy przed rzutem, zgodne z kalibracją"),
    after: UploadFile = File(..., description="Zdjęcie tarczy po jednym rzucie, w tej samej rozdzielczości"),
    calibrationId: str = Form(...),
    reference: UploadFile | None = File(None, description="Oryginalne zdjęcie użyte do kalibracji, jeśli `before` to późniejszy kadr"),
    additionalFrames: list[UploadFile] = File(default_factory=list, description="Pole starszych klientów. Punktowana jest para before/after."),
    cameraFrame: str | None = Form(None, max_length=400),
):
    """Policz punkty tylko dla nowej lotki.

    `hit` oznacza piksele wyprostowanej tarczy 1000×1000, a `imageHit` piksele zdjęcia
    `after`. Przy `noNewDart` lub `uncertain` wynik `score` ma wartość `null`.
    Wykryte trafienie poza punktowanym obszarem ma `detected: true` i `score: 0`.
    `tipSource: geometry` oznacza oszacowanie na podstawie kształtu zmiany.
    """
    if len(additionalFrames) >= VISION.max_batch_frames:
        raise HTTPException(status_code=400, detail="Za dużo klatek rzutu")
    trace = VisionTrace.create()
    try:
        before_image = await _read_image(before, trace, "before_input")
        after_image = await _read_image(after, trace, "after_input")
        calibration_id, points, size, matrix, source = _load_calibration(calibrationId)
        _validate_resolution(before_image, size, "before")
        _validate_resolution(after_image, size, "after")
        _validate_camera(source, cameraFrame)
        reference_image = None if reference is None else await _read_image(reference, trace, "reference_input")
        if reference_image is not None:
            _validate_resolution(reference_image, size, "reference")
        operation = partial(score_throw, matrix=matrix, camera_metadata=cameraFrame, trace=trace)
        result = await _run_analysis(operation, before_image, after_image, points, reference_image)
        response = {"success": True, "calibrationId": calibration_id, **result}
        if trace is not None:
            trace.metadata("response", httpStatus=200, **response)
        return response
    except HTTPException as error:
        if trace is not None:
            trace.metadata("response", httpStatus=error.status_code, detail=error.detail)
        raise
