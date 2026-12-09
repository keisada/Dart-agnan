from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from app.services.analysis_service import score_throw
from app.services.vision.dart_detector import estimate_alignment
from app.services.vision.dart_geometry import DartShape
from app.services.vision.dart_tip_model import TARGET_SIZE
from app.services.vision.perspective import calibration_matrix


class ScoreThrowTest(TestCase):
    points = [[500, 50], [900, 350], [500, 650], [100, 350]]

    @patch("app.services.analysis_service.predict_heatmap")
    def test_picks_new_tip_and_projects_it_back_to_the_after_image(self, predict):
        before = np.full((768, 1024, 3), 90, dtype=np.uint8)
        cv2.line(before, (218, 330), (265, 348), (230, 230, 230), 7)
        after = before.copy()
        cv2.circle(after, (225, 332), 9, (20, 20, 20), -1)
        cv2.line(after, (500, 170), (570, 190), (250, 250, 250), 8)

        before_heatmap = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)
        before_heatmap[240, 100] = 0.86
        after_heatmap = np.zeros_like(before_heatmap)
        after_heatmap[243, 104] = 0.99  # Earlier dart, despite a small change near it.
        after_heatmap[320, 340] = 0.95  # Strong activation without an image change.
        after_heatmap[125, 256] = 0.8
        predict.side_effect = [before_heatmap, after_heatmap]

        result = score_throw(before, after, self.points)

        self.assertTrue(result["detected"])
        self.assertEqual((result["field"], result["sector"], result["multiplier"], result["score"]), ("T20", 20, 3, 60))
        self.assertAlmostEqual(result["hit"]["x"], 500.4765625)
        self.assertAlmostEqual(result["hit"]["y"], 244.6171875)
        self.assertAlmostEqual(result["imageHit"]["x"], 500.4485294118, places=6)
        self.assertAlmostEqual(result["imageHit"]["y"], 169.7297794118, places=6)

    @patch("app.services.analysis_service.predict_heatmap")
    def test_visible_change_without_a_reliable_tip_has_no_score(self, predict):
        before = np.zeros((768, 1024, 3), dtype=np.uint8)
        after = before.copy()
        cv2.line(after, (500, 170), (570, 190), (250, 250, 250), 8)
        predict.return_value = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)

        result = score_throw(before, after, self.points)

        self.assertFalse(result["detected"])
        self.assertEqual(result["detectionStatus"], "uncertain")
        self.assertEqual(result["detectionReason"], "tipNotLocalized")
        self.assertIsNone(result["score"])

    @patch("app.services.analysis_service.predict_heatmap")
    @patch("app.services.analysis_service.calibration_matrix", side_effect=AssertionError("recalibration"))
    def test_uses_saved_homography_for_both_images_of_later_throw(self, recompute, predict):
        reference = np.full((768, 1024, 3), 90, dtype=np.uint8)
        saved = calibration_matrix(self.points, 1024, 768)
        before = reference.copy()
        cv2.line(before, (220, 330), (270, 350), (230, 230, 230), 7)
        after = before.copy()
        cv2.line(after, (500, 170), (570, 190), (250, 250, 250), 8)
        empty = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)
        hit = empty.copy()
        hit[125, 256] = 0.9
        predict.side_effect = [empty, hit]

        with patch("app.services.vision.registration.cv2.warpPerspective", wraps=cv2.warpPerspective) as warp:
            result = score_throw(before, after, self.points, reference, matrix=saved)

        self.assertEqual(result["field"], "T20")
        self.assertEqual(warp.call_count, 6)
        for call in warp.call_args_list:
            np.testing.assert_array_equal(call.args[1], saved)
        recompute.assert_not_called()

    @patch("app.services.analysis_service.predict_heatmap")
    def test_slight_movement_of_a_previously_visible_dart_is_not_a_new_throw(self, predict):
        reference = np.full((768, 1024, 3), 90, dtype=np.uint8)
        before = reference.copy()
        after = reference.copy()
        cv2.line(before, (480, 250), (680, 250), (240, 240, 240), 7)
        cv2.line(after, (480, 253), (680, 253), (240, 240, 240), 7)

        result = score_throw(before, after, self.points, reference)

        self.assertEqual(result["detectionStatus"], "noNewDart")
        self.assertIsNone(result["score"])
        predict.assert_not_called()

    @patch("app.services.analysis_service.describe_dart_shape")
    @patch("app.services.analysis_service.board_changes")
    @patch("app.services.analysis_service.predict_heatmap")
    def test_s4_cannot_be_overridden_by_a_geometry_guess_outside_the_difference(self, predict, changes, shape):
        before = np.zeros((768, 1024, 3), dtype=np.uint8)
        after = before.copy()
        after[5, 5] = 100
        mask = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.uint8)
        mask[158:166, 380:400] = 255
        changes.return_value = (mask, mask.copy())
        empty = np.zeros_like(mask, dtype=np.float32)
        hit = empty.copy()
        hit[159, 389] = 0.9
        predict.side_effect = [empty, hit, empty, hit]

        shape.return_value = DartShape(np.float32([[100, 256], [150, 256]]), (100, 256), (150, 256), 1.0)
        result = score_throw(before, after, self.points)
        self.assertEqual((result["field"], result["score"]), ("S4", 4))
        self.assertEqual(result["candidates"][-1]["rejected"], "existingContour")

        shape.return_value = DartShape(np.float32([[390, 160], [440, 167]]), (390, 160), (440, 167), 1.0)
        result = score_throw(before, after, self.points)
        self.assertEqual((result["field"], result["score"], result["tipSource"]), ("S4", 4, "model"))

    def test_sift_recovers_full_resolution_coordinates_on_sample_photo(self):
        sample = Path(__file__).resolve().parents[1] / "data" / "dartboard.jpg"
        before = cv2.imread(str(sample))
        height, width = before.shape[:2]
        camera_motion = np.float64([[1, 0, 11], [0, 1, -8], [0, 0, 1]])
        after = cv2.warpPerspective(before, camera_motion, (width, height))

        alignment, _, _ = estimate_alignment(before, after)

        points = np.float64([[[470, 498], [861, 910], [477, 1320], [200, 922]]])
        aligned = cv2.perspectiveTransform(points, alignment)
        np.testing.assert_allclose(aligned, points + [11, -8], atol=1.5)
