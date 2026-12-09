import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from app.services.analysis_service import _confirm_frames, _unscored_throw, score_throw
from app.services.vision.config import VISION
from app.services.vision.dart_candidates import rank_tips
from app.services.vision.dart_geometry import DartShape, describe_dart_shape
from app.services.vision.perspective import calibration_matrix, project_heatmap, resize_matrix, resize_points
from app.services.vision.registration import project
from replay_darts import load_calibration, replay_video
from roi_fixtures import roi_heatmap


class VisionPipelineTest(TestCase):
    points = [[500, 75], [925, 500], [500, 925], [75, 500]]

    def test_pixel_centers_and_inverse_projection_at_two_source_sizes(self):
        targets = np.float64(self.points)
        peaks = np.float64([[389.0, 159.0], [255.0, 255.0]])
        for width, height in ((720, 1280), (1080, 1920)):
            source = np.float64([[.50, .22], [.84, .48], [.49, .77], [.17, .51]]) * (width, height)
            matrix = calibration_matrix(source, width, height)
            np.testing.assert_allclose(project(source, matrix), targets, atol=1e-4)
            board = resize_points(peaks, VISION.model_size, VISION.board_size)
            image = project(board, np.linalg.inv(matrix))
            np.testing.assert_allclose(project(image, matrix), board, atol=1e-6)
            np.testing.assert_allclose(resize_points(board, VISION.board_size, VISION.model_size), peaks)
        with self.assertRaisesRegex(ValueError, "kolejności"):
            calibration_matrix(self.points[::-1], 1000, 1000)

    def test_raw_model_points_project_to_image_and_board_with_pixel_centers(self):
        model = (512, 512)
        peaks = np.float64([[349, 160], [211, 290]])
        for width, height in ((720, 1280), (1920, 1080)):
            with self.subTest(width=width, height=height):
                source = (width, height)
                points = np.float64([[.50, .22], [.84, .48], [.49, .77], [.17, .51]]) * source
                to_board = calibration_matrix(points, width, height)
                model_to_image = resize_matrix(model, source)
                original = (peaks + 0.5) * np.array(source) / model - 0.5
                np.testing.assert_allclose(project(peaks, model_to_image), original)
                board = project(original, to_board)
                np.testing.assert_allclose(project(peaks, to_board @ model_to_image), board)
                grid_points = resize_points(board, 1000, 512)
                to_grid = resize_matrix((1000, 1000), model) @ to_board @ model_to_image
                np.testing.assert_allclose(project(peaks, to_grid), grid_points)
                np.testing.assert_allclose(project(grid_points, np.linalg.inv(to_grid)), peaks)

    def test_projected_heatmap_keeps_a_narrow_peak_and_excludes_outside_responses(self):
        heatmap = np.zeros((512, 512), dtype=np.float32)
        heatmap[170, 190] = 0.20
        heatmap[40, 4] = 0.99
        to_grid = np.float64([[0.55, 0.04, -25.4], [0.03, 0.60, 12.2], [0.0001, -0.0002, 1]])
        projected = project_heatmap(heatmap, to_grid)
        x, y = np.rint(project((190, 170), to_grid)[0]).astype(int)
        self.assertEqual(projected[y, x], heatmap[170, 190])
        self.assertEqual(projected.max(), heatmap[170, 190])

    def test_flight_width_handles_tip_facing_outward_and_rejects_an_undirected_shadow(self):
        mask = np.zeros((512, 512), dtype=np.uint8)
        cv2.line(mask, (260, 256), (420, 256), 255, 4)
        shadow = describe_dart_shape(mask, mask, 217.6)
        self.assertIsNotNone(shadow)
        self.assertIsNone(shadow.tip)
        cv2.ellipse(mask, (270, 256), (20, 15), 0, 0, 360, 255, -1)
        dart = describe_dart_shape(mask, mask, 217.6)
        np.testing.assert_allclose(dart.tip, (420, 256), atol=5)

    def test_ranking_prefers_narrow_tip_over_stronger_activation_on_the_flight(self):
        mask = np.zeros((512, 512), dtype=np.uint8)
        cv2.line(mask, (260, 256), (420, 256), 255, 4)
        cv2.ellipse(mask, (270, 256), (20, 15), 0, 0, 360, 255, -1)
        shape = describe_dart_shape(mask, mask, 217.6)
        before = np.zeros_like(mask, dtype=np.float32)
        after = before.copy()
        after[256, 270] = 0.95
        after[256, 419] = 0.27
        ranked = rank_tips(before, after, np.ones_like(mask, dtype=bool), mask, mask, shape, mask)
        self.assertEqual(next(item for item in ranked if item.point == (270, 256)).rejected, "flightEnd")
        accepted = next(item for item in ranked if item.rejected is None)
        self.assertGreater(accepted.point[0], 410)

    @patch("app.services.vision.dart_roi.predict_heatmap")
    def test_occlusion_without_reliable_alignment_does_not_run_the_model(self, predict):
        before = np.full((1000, 1000, 3), 80, dtype=np.uint8)
        after = before.copy()
        after[200:800, 200:800] = (120, 150, 210)
        result = score_throw(before, after, self.points)
        self.assertEqual(result["detectionReason"], "alignmentFailed")
        predict.assert_not_called()

    @patch("app.services.analysis_service.estimate_alignment")
    @patch("app.services.vision.dart_roi.predict_heatmap")
    @patch("app.services.vision.dart_roi.describe_dart_shape")
    @patch("app.services.analysis_service.board_changes")
    def test_large_change_with_reliable_alignment_checks_new_tip(self, changes, describe, predict, align):
        baseline = np.full((1000, 1000, 3), 80, dtype=np.uint8)
        after = baseline.copy()
        after[5, 5] = 100
        align.return_value = (np.eye(3), 120, 115)
        changes.side_effect = lambda _before, _after, valid: (
            valid.astype(np.uint8) * 255, valid.astype(np.uint8) * 24,
        )
        tip = (256, 125)
        flight = (296, 135)
        describe.return_value = DartShape(np.float32([tip, flight]), tip, flight, 0.9)
        tip_x, tip_y = resize_points(np.asarray(tip), 512, 1000)
        predict.side_effect = lambda crop: roi_heatmap(crop, (tip_x, tip_y, .85))

        result = score_throw(baseline, after, self.points)

        self.assertEqual(align.call_count, 1)
        self.assertEqual(predict.call_count, 1)
        self.assertEqual(result["tipSource"], "model")
        self.assertEqual(result["field"], "T20")

    def test_persistent_and_unsupported_peaks_do_not_hide_a_weaker_new_tip(self):
        valid = np.ones((512, 512), dtype=bool)
        mask = np.zeros_like(valid, dtype=np.uint8)
        cv2.line(mask, (240, 260), (290, 267), 255, 4)
        before = np.zeros_like(mask, dtype=np.float32)
        before[262, 252] = 0.9
        after = np.zeros_like(before)
        after[261, 255] = 0.99
        after[350, 370] = 0.98
        after[260, 240] = 0.21

        ranked = rank_tips(before, after, valid, mask, mask, None, mask)

        self.assertEqual({candidate.point: candidate.rejected for candidate in ranked}, {
            (255, 261): "alreadyPresent", (370, 350): "outsideDifference", (240, 260): None,
        })

    @staticmethod
    def candidate(x, score=4, confidence=.8):
        return {"score": score, "sector": score, "field": f"S{score}", "multiplier": 1,
                "hit": {"x": x, "y": 320}, "imageHit": {"x": x, "y": 320},
                "confidence": confidence, "rejected": None, "peakStrength": .8, "tipSource": "model"}

    def test_temporal_consensus_uses_the_candidate_persisting_in_the_latest_frame(self):
        a = self.candidate(760)
        distractor = self.candidate(400, 11, .83)
        results = [
            _unscored_throw("uncertain", "multipleCandidateTips", [distractor, a]),
            _unscored_throw("uncertain", "tipNotLocalized", []),
            _unscored_throw("uncertain", "multipleCandidateTips", [self.candidate(763), distractor | {"hit": {"x": 310, "y": 320}}]),
        ]
        selected = _confirm_frames(results)
        self.assertEqual((selected["score"], selected["confirmedFrames"], selected["hit"]["x"]), (4, 2, 763))

    def test_tied_tracks_and_occluded_latest_frame_do_not_emit_points(self):
        frame = _unscored_throw("uncertain", "multipleCandidateTips", [self.candidate(760), self.candidate(400, 11)])
        self.assertEqual(_confirm_frames([frame, frame])["detectionReason"], "multipleCandidateTips")
        blocked = _unscored_throw("uncertain", "largeImageChange")
        self.assertEqual(_confirm_frames([frame, frame, blocked])["detectionReason"], "largeImageChange")

    @patch("app.services.analysis_service.estimate_alignment", side_effect=AssertionError("SIFT"))
    def test_lighting_change_does_not_trigger_extra_registration(self, align):
        baseline = np.full((1000, 1000, 3), 80, dtype=np.uint8)
        result = score_throw(baseline, baseline + 30, self.points)
        self.assertEqual(result["detectionStatus"], "noNewDart")
        align.assert_not_called()

    @patch("app.services.vision.dart_roi.predict_heatmap")
    def test_new_darts_next_to_existing_darts_then_removal_and_exposure(self, predict):
        reference = np.full((1000, 1000, 3), 65, dtype=np.uint8)
        baseline = reference
        for x, y, end in [(280, 170, (570, 210)), (380, 185, (860, 370)), (380, 195, (860, 450))]:
            image = baseline.copy()
            tip = resize_points(np.array([x, y]), 512, 1000).round().astype(int)
            cv2.line(image, tuple(tip), end, (235, 235, 235), 5)
            predict.side_effect = lambda crop: roi_heatmap(crop, (*tip, .86))
            result = score_throw(baseline, image, self.points, reference)
            self.assertTrue(result["detected"], result)
            self.assertEqual(result["confirmedFrames"], 1)
            baseline = image
        predict.reset_mock()
        cleared = reference + 20
        result = score_throw(baseline, cleared, self.points, reference)
        self.assertEqual(result["detectionStatus"], "noNewDart")
        predict.assert_not_called()

    def test_offline_mp4_and_diagnostics_for_an_empty_board(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            path = directory / "replay.mp4"
            calibration = directory / "cal.json"
            scaled = np.asarray(self.points) * .32
            calibration.write_text(json.dumps({"points": scaled.tolist(), "imageWidth": 320, "imageHeight": 320}))
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 320))
            if not writer.isOpened():
                self.skipTest("OpenCV nie ma kodera MP4 w tym środowisku")
            try:
                for _ in range(12):
                    writer.write(np.full((320, 320, 3), 70, dtype=np.uint8))
            finally:
                writer.release()
            events = list(replay_video(path, load_calibration(calibration), debug_directory=directory / "trace"))
            self.assertTrue(events)
            self.assertTrue(all(event["detectionStatus"] == "noNewDart" for event in events))
            self.assertTrue(list((directory / "trace").glob("*/calibration.png")))
            self.assertTrue(list((directory / "trace").glob("*/result.json")))
