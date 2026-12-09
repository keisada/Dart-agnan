import cv2
import numpy as np

from app.services.vision.board_detector import detect_board
from app.services.vision.config import VISION
from app.services.vision.dart_candidates import rank_tips
from app.services.vision.dart_detector import ImageAlignmentError, estimate_alignment
from app.services.vision.dart_geometry import board_changes, describe_dart_shape
from app.services.vision.dart_tip_model import TARGET_SIZE, interpret_heatmap, predict_heatmap
from app.services.vision.diagnostics import VisionTrace
from app.services.vision.perspective import DOUBLE_OUTER_RADIUS_RATIO, calibration_matrix, normalize_board, resize_points
from app.services.vision.registration import CameraMovedError, align_to_calibration, board_mask, project, warp_board
from app.services.vision.scoring import SECTORS, calculate_score, calibrate_rings, score_hit, standard_radii


def _warp_coverage(image: np.ndarray, matrix: np.ndarray, size: int) -> np.ndarray:
    source = np.full(image.shape[:2], 255, dtype=np.uint8)
    return cv2.warpPerspective(source, matrix, (size, size), flags=cv2.INTER_NEAREST)


def _heatmap_coverage(coverage: np.ndarray) -> np.ndarray:
    resized = cv2.resize(coverage, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.erode(resized, np.ones((7, 7), dtype=np.uint8)) == 255


def _heatmap_to_board(points: np.ndarray, size: int) -> np.ndarray:
    return resize_points(points, TARGET_SIZE, size)


def analyze_board(image: np.ndarray, calibration_points: list, *, matrix=None) -> dict:
    normalized, matrix = normalize_board(image, calibration_points, matrix=matrix)
    size = normalized.shape[0]
    center = (size / 2, size / 2)

    board = detect_board(image)
    try:
        radii = calibrate_rings(normalized)
        scoring_calibration = "detectedRings"
    except ValueError:
        # The four calibration points mark the outer double ring.
        radii = standard_radii(size * DOUBLE_OUTER_RADIUS_RATIO)
        scoring_calibration = "standardRadii"

    heatmap = predict_heatmap(normalized)
    # Ignore peaks near the artificial border created by the perspective warp.
    valid = _heatmap_coverage(_warp_coverage(image, matrix, size))
    prediction = interpret_heatmap(heatmap, valid)
    peaks = prediction.peaks
    darts = []
    if peaks:
        model_points = np.array([(x, y) for x, y, _ in peaks], dtype=np.float64)
        # Undo the model resize, then the homography for the source image coordinates.
        board_points = _heatmap_to_board(model_points, size)
        image_points = cv2.perspectiveTransform(board_points[None, :, :], np.linalg.inv(matrix))[0]

        for (x, y), (board_x, board_y), (_, _, strength) in zip(image_points, board_points, peaks):
            field, score = calculate_score(board_x, board_y, center, radii)
            darts.append({
                "impact": {"x": float(x), "y": float(y)},
                "normalizedImpact": {"x": float(board_x), "y": float(board_y)},
                "peakStrength": strength,
                "field": field,
                "score": score,
            })

    return {
        "boardDetected": board is not None,
        "calibrated": True,
        "board": board,
        "normalizedBoard": {"width": size, "height": size},
        "scoringCalibration": scoring_calibration,
        "detectionStatus": prediction.status,
        "detectionReason": prediction.reason,
        "dartsDetected": len(darts),
        "darts": darts,
        "totalScore": None if prediction.status == "uncertain" else sum(dart["score"] for dart in darts),
    }


def _unscored_throw(status, reason, candidates=(), frames=1):
    return {
        "detected": False, "detectionStatus": status, "detectionReason": reason,
        "field": None, "sector": None, "multiplier": None, "score": None,
        "hit": None, "imageHit": None, "peakStrength": None, "tipSource": None,
        "confidence": None, "candidates": list(candidates),
        "framesAnalyzed": frames, "confirmedFrames": 0,
    }


def _point(values):
    return {"x": float(values[0]), "y": float(values[1])}


def _candidate_result(candidate, to_board, size):
    xy = _heatmap_to_board(np.asarray(candidate.point), size)
    field = score_hit(*xy, (size / 2, size / 2), standard_radii(size * DOUBLE_OUTER_RADIUS_RATIO))
    return {
        **field._asdict(),
        "hit": _point(xy),
        "imageHit": _point(project(xy, np.linalg.inv(to_board))[0]),
        "tipSource": candidate.source,
        "peakStrength": candidate.peak,
        "confidence": candidate.confidence,
        "rejected": candidate.rejected,
    }


def _detected(candidate, candidates, frames=1, confirmed=1):
    return {
        "detected": True, "detectionStatus": "detected", "detectionReason": None,
        **{key: value for key, value in candidate.items() if key != "rejected"},
        "candidates": candidates, "framesAnalyzed": frames, "confirmedFrames": confirmed,
    }


def _near(first, second, radius):
    return np.hypot(first["hit"]["x"] - second["hit"]["x"], first["hit"]["y"] - second["hit"]["y"]) <= radius


def _select_frame(candidates):
    eligible = [item for item in candidates if item["rejected"] is None and item["confidence"] >= VISION.min_confidence]
    if not eligible:
        return _unscored_throw("uncertain", "tipNotLocalized", candidates)

    best = eligible[0]
    merge_radius = VISION.candidate_merge_px * VISION.board_size / TARGET_SIZE
    runner_up = next(
        (item for item in eligible[1:] if not _near(best, item, merge_radius)),
        None,
    )
    if runner_up is not None and best["confidence"] - runner_up["confidence"] < VISION.winning_margin:
        return _unscored_throw("uncertain", "multipleCandidateTips", candidates)
    return _detected(best, candidates)


def _confirm_frames(results):
    latest = results[-1]
    frame_count = len(results)
    candidates = latest["candidates"]
    if any(item["detectionReason"] == "cameraMoved" for item in results):
        return _unscored_throw("uncertain", "cameraMoved", candidates, frame_count)
    if all(item["detectionStatus"] == "noNewDart" for item in results):
        return _unscored_throw("noNewDart", "noImageChange", frames=frame_count)
    if latest["detectionReason"] in {"largeImageChange", "insufficientOverlap", "alignmentFailed"}:
        return _unscored_throw("uncertain", latest["detectionReason"], candidates, frame_count)

    matches = []
    for candidate in candidates:
        if candidate["rejected"] is not None or candidate["confidence"] < VISION.min_confidence:
            continue
        scores = [candidate["confidence"]]
        for earlier in results[:-1]:
            similar = [
                other["confidence"] for other in earlier["candidates"]
                if other["rejected"] is None and other["confidence"] >= VISION.min_confidence
                and other["field"] == candidate["field"]
                and _near(candidate, other, VISION.consensus_radius_px)
            ]
            if similar:
                scores.append(max(similar))
        if len(scores) >= VISION.min_confirmed_frames:
            matches.append((len(scores), float(np.mean(scores)), candidate))
    matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if not matches:
        return _unscored_throw("uncertain", "awaitingStableTip", candidates, frame_count)

    count, confidence, best = matches[0]
    runner_up = next(
        ((votes, score) for votes, score, other in matches[1:]
         if not _near(best, other, VISION.consensus_radius_px) or best["field"] != other["field"]),
        None,
    )
    if runner_up is not None and runner_up[0] == count and confidence - runner_up[1] < VISION.winning_margin:
        return _unscored_throw("uncertain", "multipleCandidateTips", candidates, frame_count)
    return _detected({**best, "confidence": confidence}, candidates, frame_count, count)


def _draw_debug(frame, changed, shape, candidates, result, trace, prefix):
    overlay = frame.image.copy()
    size = overlay.shape[0]
    contour_mask = cv2.resize(changed, (size, size), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (220, 180, 0), 1)
    if shape is not None:
        a, b = np.rint(_heatmap_to_board(shape.endpoints, size)).astype(int)
        cv2.line(overlay, tuple(a), tuple(b), (0, 210, 255), 2)
    for candidate in candidates:
        xy = tuple(round(candidate["hit"][axis]) for axis in ("x", "y"))
        color = (0, 0, 220) if candidate["rejected"] else (20, 220, 20)
        cv2.circle(overlay, xy, 7, color, 2)
        cv2.putText(overlay, f'{candidate["confidence"]:.2f}', xy, cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
    if result["hit"] is not None:
        xy = tuple(round(result["hit"][axis]) for axis in ("x", "y"))
        cv2.drawMarker(overlay, xy, (255, 255, 255), cv2.MARKER_CROSS, 26, 2)
        cv2.putText(overlay, result["field"], (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    trace.image(f"{prefix}_contours_axis_candidates", overlay)


def _draw_scored_segment(image, result, hit):
    size = image.shape[0]
    center = (size // 2, size // 2)
    radii = standard_radii(size * DOUBLE_OUTER_RADIUS_RATIO)
    field, sector = result["field"], result["sector"]
    color = (0, 215, 255)
    if sector == "BULL":
        cv2.circle(image, center, round(radii["bull_inner"]), color, 2)
        if field == "OUTER BULL":
            cv2.circle(image, center, round(radii["bull_outer"]), color, 2)
    elif sector in SECTORS:
        angle = SECTORS.index(sector) * 18 - 90
        if field.startswith("D"):
            inner, outer = radii["double_inner"], radii["double_outer"]
        elif field.startswith("T"):
            inner, outer = radii["triple_inner"], radii["triple_outer"]
        elif np.linalg.norm(np.subtract(hit, center)) < radii["triple_inner"]:
            inner, outer = radii["bull_outer"], radii["triple_inner"]
        else:
            inner, outer = radii["triple_outer"], radii["double_inner"]
        outline = np.concatenate([
            cv2.ellipse2Poly(center, (round(outer),) * 2, 0, angle - 9, angle + 9, 1),
            cv2.ellipse2Poly(center, (round(inner),) * 2, 0, angle - 9, angle + 9, 1)[::-1],
        ])
        cv2.polylines(image, [outline], True, color, 2)


def _score_frame(before, after, before_heatmap, existing, region, trace, prefix):
    size = before.image.shape[0]
    common = before.coverage & after.coverage & region
    if np.count_nonzero(common) < VISION.min_coverage * np.count_nonzero(before.coverage & region):
        return _unscored_throw("uncertain", "insufficientOverlap")

    valid = _heatmap_coverage(common.astype(np.uint8) * 255)
    frame_size = (TARGET_SIZE, TARGET_SIZE)
    model_before = cv2.resize(before.image, frame_size, interpolation=cv2.INTER_AREA)
    model_after = cv2.resize(after.image, frame_size, interpolation=cv2.INTER_AREA)
    changed, evidence = board_changes(model_before, model_after, valid)
    if trace is not None:
        trace.image(f"{prefix}_difference", evidence)
        trace.image(f"{prefix}_mask", changed)
    changed_count = cv2.countNonZero(changed)
    if changed_count == 0:
        return _unscored_throw("noNewDart", "noImageChange")
    if changed_count > VISION.max_changed_fraction * np.count_nonzero(valid):
        return _unscored_throw("uncertain", "largeImageChange")

    novel = changed.copy()
    novel[existing] = 0
    if not cv2.countNonZero(novel):
        return _unscored_throw("noNewDart", "alreadyPresent")
    radius = TARGET_SIZE * DOUBLE_OUTER_RADIUS_RATIO
    shape = describe_dart_shape(novel, np.where(existing, 0, evidence), radius)
    if shape is None:
        shape = describe_dart_shape(changed, evidence, radius)
    ranked = rank_tips(before_heatmap(model_before), predict_heatmap(model_after), valid, changed, evidence, shape, novel)
    candidates = [_candidate_result(candidate, after.to_board, size) for candidate in ranked]
    result = _select_frame(candidates)
    if trace is not None:
        _draw_debug(after, changed, shape, candidates, result, trace, prefix)
    return result


def score_throw(
    before: np.ndarray,
    after: np.ndarray,
    calibration_points: list,
    reference: np.ndarray | None = None,
    *,
    matrix=None,
    additional_frames=(),
    debug_directory=None,
    camera_metadata=None,
) -> dict:
    frames = (*additional_frames, after)
    if len(frames) > VISION.max_batch_frames:
        raise ValueError("Za dużo klatek rzutu")
    if any(frame.shape != before.shape for frame in frames):
        raise ValueError("Zdjęcia muszą mieć taką samą rozdzielczość")
    if reference is not None and reference.shape != before.shape:
        raise ValueError("Zdjęcie kalibracyjne musi mieć taką samą rozdzielczość")

    trace = VisionTrace.create(debug_directory)
    calibration_image = before if reference is None else reference
    size = VISION.board_size
    if matrix is None:
        matrix = calibration_matrix(calibration_points, before.shape[1], before.shape[0], size)
    canonical = warp_board(calibration_image, matrix, size, "calibration")
    region = board_mask(size)

    if trace is not None:
        trace.image("calibration", calibration_image)
        trace.image("calibration_board", canonical.image)
        trace.image("before", before)
        trace.metadata("calibration", originalShape=calibration_image.shape, boardSize=size,
                       camera=camera_metadata, points=calibration_points, toBoard=matrix)

    try:
        baseline = align_to_calibration(calibration_image, before, calibration_points, canonical, region, estimate_alignment)
    except CameraMovedError:
        result = _unscored_throw("uncertain", "cameraMoved", frames=len(frames))
        if trace is not None:
            trace.metadata("result", reason="cameraMoved", result=result)
        return result

    if trace is not None:
        trace.image("before_board", baseline.image)
        trace.metadata("before_transform", toBoard=baseline.to_board, alignment=baseline.alignment,
                       motion=baseline.corner_motion, residual=baseline.residual)

    existing = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=bool)
    if baseline is not canonical:
        frame_size = (TARGET_SIZE, TARGET_SIZE)
        valid = _heatmap_coverage((canonical.coverage & baseline.coverage & region).astype(np.uint8) * 255)
        model_reference = cv2.resize(canonical.image, frame_size, interpolation=cv2.INTER_AREA)
        model_before = cv2.resize(baseline.image, frame_size, interpolation=cv2.INTER_AREA)
        previous, _ = board_changes(model_reference, model_before, valid)
        side = 2 * VISION.old_edge_radius + 1
        existing = cv2.dilate(previous, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))) > 0

    previous_heatmap = None

    def before_heatmap(image):
        nonlocal previous_heatmap
        if previous_heatmap is None:
            previous_heatmap = predict_heatmap(image)
        return previous_heatmap

    results = []
    latest_board = None
    for index, frame in enumerate(frames):
        latest_board = None
        prefix = f"after_{index}"
        if trace is not None:
            trace.image(prefix, frame)
        if np.array_equal(before, frame):
            result = _unscored_throw("noNewDart", "noImageChange")
        else:
            try:
                registered = align_to_calibration(
                    calibration_image, frame, calibration_points, canonical, region, estimate_alignment,
                )
                latest_board = registered.image
                if trace is not None:
                    trace.image(f"{prefix}_board", registered.image)
                    trace.metadata(f"{prefix}_transform", originalShape=frame.shape, toBoard=registered.to_board,
                                   alignment=registered.alignment, motion=registered.corner_motion,
                                   residual=registered.residual, toImage=np.linalg.inv(registered.to_board))
                result = _score_frame(baseline, registered, before_heatmap, existing, region, trace, prefix)
            except CameraMovedError:
                result = _unscored_throw("uncertain", "cameraMoved")
            except ImageAlignmentError:
                if len(frames) == 1:
                    if trace is not None:
                        trace.metadata(f"{prefix}_result", reason="alignmentFailed")
                    raise
                result = _unscored_throw("uncertain", "alignmentFailed")
        if trace is not None:
            trace.metadata(f"{prefix}_result", reason=result["detectionReason"], result=result)
        results.append(result)

    result = results[0] if len(results) == 1 else _confirm_frames(results)
    if trace is not None:
        if result["hit"] is not None and latest_board is not None:
            overlay = latest_board.copy()
            hit = tuple(round(result["hit"][axis]) for axis in ("x", "y"))
            _draw_scored_segment(overlay, result, hit)
            cv2.drawMarker(overlay, hit, (255, 255, 255), cv2.MARKER_CROSS, 26, 2)
            cv2.putText(overlay, result["field"], (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            trace.image("confirmed_hit", overlay)
        trace.metadata("result", reason=result["detectionReason"], result=result)
    return result
