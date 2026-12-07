
import json
import logging
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.services.analysis_service import analyze_board, score_throw
from app.services.vision.dart_detector import ImageAlignmentError
from app.services.vision.dart_tip_model import DartTipModelError


router = APIRouter(
    prefix="/api",
    tags=["Analysis"]
)
logger = logging.getLogger(__name__)

MAX_SIZE = 15 * 1024 * 1024
ALLOWED = {"image/jpeg", "image/png"}

CALIBRATION_DIR = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "calibrations"
)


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


@router.post("/calibrate")
async def calibrate_board(data: CalibrationRequest):
    points = np.array(
        [[point.x, point.y] for point in data.points],
        dtype=np.float32
    )

    if not np.isfinite(points).all():
        raise HTTPException(
            status_code=400,
            detail="Nieprawidłowe współrzędne"
        )

    if (
        np.any(points[:, 0] < 0)
        or np.any(points[:, 0] >= data.imageWidth)
        or np.any(points[:, 1] < 0)
        or np.any(points[:, 1] >= data.imageHeight)
    ):
        raise HTTPException(
            status_code=400,
            detail="Punkty znajdują się poza zdjęciem"
        )

    contour = points.reshape(4, 1, 2)

    if not cv2.isContourConvex(contour):
        raise HTTPException(
            status_code=400,
            detail="Punkty nie tworzą wypukłego czworokąta"
        )

    if (
        cv2.contourArea(contour)
        < data.imageWidth * data.imageHeight * 0.001
    ):
        raise HTTPException(
            status_code=400,
            detail="Punkty są zbyt blisko siebie"
        )

    calibration_id = uuid4().hex

    calibration_data = {
        "calibrationId": calibration_id,
        "imageWidth": data.imageWidth,
        "imageHeight": data.imageHeight,
        "points": points.tolist()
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


async def _read_image(file: UploadFile) -> np.ndarray:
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


def _load_calibration(calibration_id: str) -> tuple[str, list, tuple[int, int]]:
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

    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(
            status_code=500,
            detail="Nie udało się odczytać kalibracji"
        )

    return calibration_id, points, (calibration_width, calibration_height)


def _validate_resolution(image: np.ndarray, calibration_size: tuple[int, int]) -> None:
    height, width = image.shape[:2]
    if (width, height) != calibration_size:
        raise HTTPException(
            status_code=400,
            detail="Rozdzielczość zdjęcia nie zgadza się z kalibracją"
        )


async def _run_analysis(operation, *args) -> dict:
    try:
        return await run_in_threadpool(operation, *args)
    except DartTipModelError as error:
        logger.exception("Błąd modelu grotów lotek")
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ImageAlignmentError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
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
    calibration_id, points, size = _load_calibration(calibrationId)
    _validate_resolution(image, size)
    result = await _run_analysis(analyze_board, image, points)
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


@router.post("/score", response_model=ThrowScoreResponse)
async def score_single_throw(
    before: UploadFile = File(..., description="Zdjęcie tarczy przed rzutem, zgodne z kalibracją"),
    after: UploadFile = File(..., description="Zdjęcie tarczy po jednym rzucie, w tej samej rozdzielczości"),
    calibrationId: str = Form(...),
    reference: UploadFile | None = File(None, description="Oryginalne zdjęcie użyte do kalibracji, jeśli `before` to późniejszy kadr"),
):
    """Policz punkty tylko dla nowej lotki.

    `hit` oznacza piksele wyprostowanej tarczy 1000×1000, a `imageHit` piksele zdjęcia
    `after`. Przy `noNewDart` lub `uncertain` wynik `score` ma wartość `null`.
    Wykryte trafienie poza punktowanym obszarem ma `detected: true` i `score: 0`.
    `tipSource: geometry` oznacza oszacowanie na podstawie kształtu zmiany.
    """
    before_image = await _read_image(before)
    after_image = await _read_image(after)
    calibration_id, points, size = _load_calibration(calibrationId)
    _validate_resolution(before_image, size)
    _validate_resolution(after_image, size)
    reference_image = None if reference is None else await _read_image(reference)
    if reference_image is not None:
        _validate_resolution(reference_image, size)
    result = await _run_analysis(score_throw, before_image, after_image, points, reference_image)

    return {"success": True, "calibrationId": calibration_id, **result}
