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
from app.services.vision.dart_geometry import describe_dart_shape
from app.services.vision.perspective import calibration_matrix, resize_points
from app.services.vision.registration import project
from replay_darts import load_calibration, replay_video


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

    @patch("app.services.analysis_service.estimate_alignment")
    @patch("app.services.analysis_service.predict_heatmap")
    def test_hand_sized_occlusion_does_not_run_the_model(self, predict, align):
        before = np.full((1000, 1000, 3), 80, dtype=np.uint8)
        after = before.copy()
        after[250:750, 250:750] = (120, 150, 210)
        align.return_value = (np.eye(3), 100, 95)
        result = score_throw(before, after, self.points)
        self.assertEqual(result["detectionReason"], "largeImageChange")
        predict.assert_not_called()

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

    @patch("app.services.analysis_service.estimate_alignment")
    def test_large_camera_shift_requires_recalibration(self, align):
        baseline = np.full((1000, 1000, 3), 80, dtype=np.uint8)
        shifted = baseline.copy()
        shifted[0, 0] = 0
        align.return_value = (np.float64([[1, 0, 85], [0, 1, 0], [0, 0, 1]]), 120, 110)
        result = score_throw(baseline, shifted, self.points)
        self.assertEqual(result["detectionReason"], "cameraMoved")

    @patch("app.services.analysis_service.estimate_alignment")
    @patch("app.services.analysis_service.predict_heatmap")
    def test_new_darts_next_to_existing_darts_then_removal_and_exposure(self, predict, align):
        align.return_value = (np.eye(3), 100, 95)
        reference = np.full((1000, 1000, 3), 65, dtype=np.uint8)
        baseline = reference
        old = np.zeros((512, 512), dtype=np.float32)
        for x, y, end in [(280, 170, (570, 210)), (380, 185, (860, 370)), (380, 195, (860, 450))]:
            image = baseline.copy()
            tip = resize_points(np.array([x, y]), 512, 1000).round().astype(int)
            cv2.line(image, tuple(tip), end, (235, 235, 235), 5)
            new = old.copy()
            new[y, x] = .86
            predict.side_effect = [old, new, new, new]
            result = score_throw(baseline, image, self.points, reference, additional_frames=[image.copy(), image.copy()])
            self.assertTrue(result["detected"], result)
            self.assertEqual(result["confirmedFrames"], 3)
            baseline, old = image, new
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
