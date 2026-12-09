import logging

import cv2
import numpy as np

from app.services.vision.board_detector import detect_board
from app.services.vision.config import VISION
from app.services.vision.dart_candidates import TipCandidate
from app.services.vision.dart_detector import ImageAlignmentError, estimate_alignment
from app.services.vision.dart_geometry import board_changes
from app.services.vision.dart_roi import (
    AUTO_CONFIDENCE, PRIMARY_ROI, RETRY_ROI, local_tip_candidates, new_dart_region,
)
from app.services.vision.dart_tip_model import (
    TARGET_SIZE, find_local_peaks, interpret_heatmap, predict_heatmap, resize_model_image,
)
from app.services.vision.diagnostics import VisionTrace
from app.services.vision.perspective import (
    DOUBLE_OUTER_RADIUS_RATIO, calibration_matrix, normalize_board, project_heatmap, resize_matrix, resize_points,
)
from app.services.vision.registration import align_to_calibration, board_mask, project, warp_board
from app.services.vision.scoring import SECTORS, calculate_score, calibrate_rings, score_hit, standard_radii


logger = logging.getLogger(__name__)


def _warp_coverage(image: np.ndarray, matrix: np.ndarray, size: int) -> np.ndarray:
    source = np.full(image.shape[:2], 255, dtype=np.uint8)
    return cv2.warpPerspective(source, matrix, (size, size), flags=cv2.INTER_NEAREST)


def _heatmap_coverage(coverage: np.ndarray) -> np.ndarray:
    resized = cv2.resize(coverage, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.erode(resized, np.ones((7, 7), dtype=np.uint8)) == 255


def _heatmap_to_board(points: np.ndarray, size: int) -> np.ndarray:
    return resize_points(points, TARGET_SIZE, size)


def _board_heatmap(
    image: np.ndarray, to_board: np.ndarray, board_size: int, trace: VisionTrace | None, prefix: str,
) -> np.ndarray:
    heatmap = predict_heatmap(image)
    model_size = (TARGET_SIZE, TARGET_SIZE)
    height, width = image.shape[:2]
    model_to_image = resize_matrix(model_size, (width, height))
    model_to_board = to_board @ model_to_image
    model_to_grid = resize_matrix((board_size, board_size), model_size) @ model_to_board
    normalized = project_heatmap(heatmap, model_to_grid)
    if trace is not None:
        trace.image(f"{prefix}_unet_input", resize_model_image(image))
        trace.array(f"{prefix}_unet_heatmap", heatmap)
        trace.array(f"{prefix}_unet_board_heatmap", normalized)
        peaks = [
            {
                "model": (x, y),
                "image": project((x, y), model_to_image)[0],
                "board": project((x, y), model_to_board)[0],
                "peakStrength": strength,
            }
            for x, y, strength in find_local_peaks(heatmap)
        ]
        trace.metadata(
            f"{prefix}_unet_peaks", modelToImage=model_to_image, modelToBoard=model_to_board,
            modelToRankingGrid=model_to_grid, peaks=peaks,
        )
    return normalized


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

    heatmap = _board_heatmap(image, matrix, size, VisionTrace.create(), "analysis")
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


def _board_difference(before, after, region):
    common = before.coverage & after.coverage & region
    if np.count_nonzero(common) < VISION.min_coverage * np.count_nonzero(before.coverage & region):
        return None

    valid = _heatmap_coverage(common.astype(np.uint8) * 255)
    if not valid.any():
        return None
    frame_size = (TARGET_SIZE, TARGET_SIZE)
    grid_before = cv2.resize(before.image, frame_size, interpolation=cv2.INTER_AREA)
    grid_after = cv2.resize(after.image, frame_size, interpolation=cv2.INTER_AREA)
    changed, evidence = board_changes(grid_before, grid_after, valid)
    return valid, changed, evidence


def _registered_difference(raw_before, before, raw_after, region, trace, prefix, *, retry_fraction=None):
    after = align_to_calibration(raw_after, before)
    difference = _board_difference(before, after, region)
    if difference is None:
        return after, None
    valid, changed, _ = difference
    fixed_fraction = cv2.countNonZero(changed) / np.count_nonzero(valid)
    if retry_fraction is None:
        retry_fraction = min(VISION.sift_retry_fraction, VISION.max_changed_fraction)
    if fixed_fraction < retry_fraction:
        return after, difference

    after_to_before, matches, inliers = estimate_alignment(raw_after, raw_before)
    height, width = raw_after.shape[:2]
    corners = np.float64([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    denominators = corners @ after_to_before[2, :2] + after_to_before[2, 2]
    projected = project(corners, after_to_before).astype(np.float32)
    if (
        not (np.all(denominators > 0) or np.all(denominators < 0))
        or not np.isfinite(projected).all()
        or not cv2.isContourConvex(projected)
        or cv2.contourArea(projected, oriented=True) <= 0
    ):
        raise ImageAlignmentError("Wyrównanie SIFT zniekształca kadr")

    after = warp_board(raw_after, before.to_board @ after_to_before, before.image.shape[0], "sift")
    aligned_difference = _board_difference(before, after, region)
    if aligned_difference is None:
        return after, None
    aligned_valid, aligned_changed, aligned_evidence = aligned_difference
    shared = valid & aligned_valid
    if not shared.any():
        return after, None
    fixed_residual = float(np.median(difference[2][shared]))
    aligned_residual = float(np.median(aligned_evidence[shared]))
    if trace is not None:
        trace.metadata(
            f"{prefix}_alignment", matches=matches, inliers=inliers, afterToBefore=after_to_before,
            fixedChangedFraction=fixed_fraction, fixedResidual=fixed_residual, alignedResidual=aligned_residual,
            alignedChangedFraction=cv2.countNonZero(aligned_changed) / np.count_nonzero(aligned_valid),
        )
    if aligned_residual > VISION.difference_threshold and aligned_residual >= fixed_residual:
        raise ImageAlignmentError("Wyrównanie SIFT nie zmniejszyło rozbieżności obrazów")
    return after, aligned_difference


def _clear_contours(reference_board, changed):
    """Distinguish compact or off-edge changes from thin alignment residuals."""
    frame_size = (TARGET_SIZE, TARGET_SIZE)
    grayscale = cv2.cvtColor(reference_board, cv2.COLOR_BGR2GRAY)
    grayscale = cv2.resize(grayscale, frame_size, interpolation=cv2.INTER_AREA)
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    near_edge = cv2.dilate(cv2.Canny(grayscale, 70, 170), edge_kernel) > 0
    core_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cores = cv2.morphologyEx(changed, cv2.MORPH_OPEN, core_kernel) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
    off_edge = np.bincount(labels[~near_edge].ravel(), minlength=count)
    core_areas = np.bincount(labels[cores].ravel(), minlength=count)
    noise = VISION.min_component_area
    contours = []
    for label, (x, y, width, height, area) in enumerate(stats[1:], 1):
        ys, xs = np.nonzero(labels[y:y + height, x:x + width] == label)
        narrow, length = sorted(cv2.minAreaRect(np.column_stack((xs, ys)).astype(np.float32))[1])
        off_edge_area, core_area = int(off_edge[label]), int(core_areas[label])
        if core_area < noise and off_edge_area <= noise:
            decision = "edgeResidual"
        elif area <= 2 * noise and length < 12:
            decision = "speckle"
        elif area >= 4 * noise and 24 <= length <= TARGET_SIZE / 2 and length >= 1.6 * narrow:
            decision = "dartShape"
        else:
            decision = "unresolvedContour"
        contours.append({
            "bounds": [int(x), int(y), int(width), int(height)],
            "area": int(area), "length": length, "width": narrow,
            "offEdgeArea": off_edge_area, "coreArea": core_area, "decision": decision,
        })
    return contours


def check_empty_board(reference, current, *, matrix, trace=None):
    """Compare the current board with the original empty calibration frame."""
    def finish(status, reason, **details):
        logger.info("Sprawdzenie pustej tarczy: %s (%s)", status, reason)
        if trace is not None:
            trace.metadata("clear_result", boardStatus=status, reason=reason, **details)
        return {"boardStatus": status, "reason": reason}

    if np.array_equal(reference, current):
        return finish("empty", "identicalToCalibration")

    # Clearing requires a closer match than scoring a new dart.
    size = VISION.board_size
    empty = warp_board(reference, matrix, size, "calibration")
    max_edge_fraction = 0.01
    try:
        registered, difference = _registered_difference(
            reference, empty, current, board_mask(size), trace, "clear", retry_fraction=max_edge_fraction,
        )
    except ImageAlignmentError as error:
        return finish("uncertain", "alignmentFailed", alignmentError=str(error))
    if difference is None:
        return finish("uncertain", "insufficientOverlap")

    valid, changed, evidence = difference
    fraction = cv2.countNonZero(changed) / np.count_nonzero(valid)
    contours = _clear_contours(empty.image, changed) if fraction else []
    details = {
        "changedFraction": fraction,
        "largestChange": max((contour["area"] for contour in contours), default=0),
        "alignment": registered.alignment,
        "contours": contours,
    }
    if trace is not None:
        trace.image("clear_board", registered.image)
        trace.image("clear_difference", evidence)
        trace.image("clear_mask", changed)
    if fraction > max_edge_fraction:
        return finish("uncertain", "residualChange", **details)
    if any(contour["decision"] == "dartShape" for contour in contours):
        return finish("occupied", "remainingDart", **details)
    if any(contour["decision"] == "unresolvedContour" for contour in contours):
        return finish("uncertain", "residualChange", **details)
    return finish("empty", "matchesEmptyReference", **details)


def _trace_candidate_decisions(trace, prefix, candidates, result):
    decisions = []
    for candidate in candidates:
        reason = candidate["rejected"]
        if reason is None:
            if candidate["confidence"] < VISION.min_confidence:
                reason = "belowConfidence"
            elif result["hit"] is not None:
                selected = result["hit"] == candidate["hit"] and result["tipSource"] == candidate["tipSource"]
                reason = "accepted" if selected else "lowerRank"
            else:
                reason = result["detectionReason"]
        decisions.append({**candidate, "decision": reason})
    trace.metadata(f"{prefix}_candidate_decisions", reason=result["detectionReason"], candidates=decisions)


def _score_frame(after, raw_after, difference, existing, trace, prefix):
    size = after.image.shape[0]
    if difference is None:
        return _unscored_throw("uncertain", "insufficientOverlap")
    valid, changed, evidence = difference
    if trace is not None:
        trace.image(f"{prefix}_difference", evidence)
        trace.image(f"{prefix}_mask", changed)
    changed_count = cv2.countNonZero(changed)
    if changed_count == 0:
        return _unscored_throw("noNewDart", "noImageChange")
    novel = changed.copy()
    novel[existing] = 0
    if not cv2.countNonZero(novel):
        return _unscored_throw("noNewDart", "alreadyPresent")
    if trace is not None:
        trace.image(f"{prefix}_novel_mask", novel)
    region = new_dart_region(novel, evidence)
    if region is None:
        return _unscored_throw("uncertain", "tipNotLocalized")
    if trace is not None:
        trace.image(f"{prefix}_silhouette", region.silhouette)
    broad_change = changed_count > VISION.max_changed_fraction * np.count_nonzero(valid)
    ranked = local_tip_candidates(
        raw_after, after.to_board, size, region, valid, PRIMARY_ROI, trace, prefix,
    )
    ranked.sort(key=lambda candidate: candidate.confidence, reverse=True)
    candidates = [_candidate_result(item, after.to_board, size) for item in ranked]
    result = _select_frame(candidates)
    if (
        (not result["detected"] or result["confidence"] < AUTO_CONFIDENCE)
        and min(raw_after.shape[:2]) > PRIMARY_ROI
    ):
        ranked.extend(local_tip_candidates(
            raw_after, after.to_board, size, region, valid, RETRY_ROI, trace, prefix,
        ))
        ranked.sort(key=lambda candidate: candidate.confidence, reverse=True)
        candidates = [_candidate_result(item, after.to_board, size) for item in ranked]
        result = _select_frame(candidates)

    shape = region.shape
    if result["detectionReason"] == "tipNotLocalized" and shape.tip is not None and not broad_change:
        # A geometry-only estimate follows the existing manual review path.
        x, y = np.rint(shape.tip).astype(int)
        nearby = cv2.dilate(region.silhouette, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        if 0 <= y < valid.shape[0] and 0 <= x < valid.shape[1] and valid[y, x] and nearby[y, x]:
            proposal = TipCandidate(shape.tip, "geometry", 0.47 + 0.16 * shape.continuity)
            candidates.append(_candidate_result(proposal, after.to_board, size))
            result = _select_frame(candidates)

    if trace is not None:
        _draw_debug(after, region.silhouette, shape, candidates, result, trace, prefix)
        if result["imageHit"] is not None:
            overlay = raw_after.copy()
            hit = tuple(round(result["imageHit"][axis]) for axis in ("x", "y"))
            cv2.drawMarker(overlay, hit, (255, 255, 255), cv2.MARKER_CROSS, 26, 2)
            cv2.putText(overlay, result["field"], (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            trace.image(f"{prefix}_selected_tip", overlay)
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
    trace=None,
) -> dict:
    frames = (*additional_frames, after)
    if len(frames) > VISION.max_batch_frames:
        raise ValueError("Za dużo klatek rzutu")
    if any(frame.shape != before.shape for frame in frames):
        raise ValueError("Zdjęcia muszą mieć taką samą rozdzielczość")
    if reference is not None and reference.shape != before.shape:
        raise ValueError("Zdjęcie kalibracyjne musi mieć taką samą rozdzielczość")

    trace = trace or VisionTrace.create(debug_directory)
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

    baseline = canonical
    baseline_difference = None
    if not np.array_equal(calibration_image, before):
        try:
            baseline, baseline_difference = _registered_difference(
                calibration_image, canonical, before, region, trace, "before",
            )
        except ImageAlignmentError as error:
            result = _unscored_throw("uncertain", "alignmentFailed", frames=len(frames))
            if trace is not None:
                trace.metadata("before_alignment_error", reason=str(error))
                trace.metadata("result", reason=result["detectionReason"], result=result)
            return result
        if baseline_difference is None:
            result = _unscored_throw("uncertain", "insufficientOverlap", frames=len(frames))
            if trace is not None:
                trace.metadata("result", reason=result["detectionReason"], result=result)
            return result

    if trace is not None:
        trace.image("before_board", baseline.image)
        trace.metadata("before_transform", toBoard=baseline.to_board, alignment=baseline.alignment,
                       motion=baseline.corner_motion, residual=baseline.residual)

    existing = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=bool)
    if baseline_difference is not None:
        _, previous, _ = baseline_difference
        side = 2 * VISION.old_edge_radius + 1
        existing = cv2.dilate(previous, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))) > 0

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
                registered, difference = _registered_difference(before, baseline, frame, region, trace, prefix)
            except ImageAlignmentError as error:
                result = _unscored_throw("uncertain", "alignmentFailed")
                if trace is not None:
                    trace.metadata(f"{prefix}_alignment_error", reason=str(error))
            else:
                latest_board = registered.image
                if trace is not None:
                    trace.image(f"{prefix}_board", registered.image)
                    trace.metadata(f"{prefix}_transform", originalShape=frame.shape, toBoard=registered.to_board,
                                   alignment=registered.alignment, motion=registered.corner_motion,
                                   residual=registered.residual, toImage=np.linalg.inv(registered.to_board))
                result = _score_frame(registered, frame, difference, existing, trace, prefix)
        if trace is not None:
            trace.metadata(f"{prefix}_result", reason=result["detectionReason"], result=result)
            _trace_candidate_decisions(trace, prefix, result["candidates"], result)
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
