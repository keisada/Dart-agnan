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
from roi_fixtures import roi_heatmap


class ScoreThrowTest(TestCase):
    points = [[500, 50], [900, 350], [500, 650], [100, 350]]

    @patch("app.services.vision.dart_roi.predict_heatmap")
    def test_picks_new_tip_and_projects_it_back_to_the_after_image(self, predict):
        reference = np.full((768, 1024, 3), 90, dtype=np.uint8)
        before = reference.copy()
        cv2.line(before, (218, 330), (265, 348), (230, 230, 230), 7)
        after = before.copy()
        cv2.circle(after, (225, 332), 9, (20, 20, 20), -1)
        cv2.line(after, (500, 170), (570, 190), (250, 250, 250), 8)

        predict.side_effect = lambda crop: roi_heatmap(crop, (501, 171, .8), (527, 220, .99))

        result = score_throw(before, after, self.points, reference)

        self.assertEqual(predict.call_args_list[0].args[0].shape, (256, 256, 3))
        for call in predict.call_args_list:
            self.assertTrue(np.shares_memory(call.args[0], after))
            self.assertFalse(np.shares_memory(call.args[0], before))
        self.assertTrue(result["detected"])
        self.assertEqual((result["field"], result["sector"], result["multiplier"], result["score"]), ("T20", 20, 3, 60))
        matrix = calibration_matrix(self.points, 1024, 768)
        self.assertAlmostEqual(result["imageHit"]["x"], 501, delta=0.3)
        self.assertAlmostEqual(result["imageHit"]["y"], 171, delta=0.3)
        image_xy = np.float64([[list(result["imageHit"].values())]])
        expected = cv2.perspectiveTransform(image_xy, matrix)[0, 0]
        np.testing.assert_allclose(list(result["hit"].values()), expected)
        self.assertIn("outsideDifference", [candidate["rejected"] for candidate in result["candidates"]])

    @patch("app.services.vision.dart_roi.predict_heatmap")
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

    @patch("app.services.vision.dart_roi.predict_heatmap")
    @patch("app.services.analysis_service.calibration_matrix", side_effect=AssertionError("recalibration"))
    def test_uses_saved_homography_for_both_images_of_later_throw(self, recompute, predict):
        reference = np.full((768, 1024, 3), 90, dtype=np.uint8)
        saved = calibration_matrix(self.points, 1024, 768)
        before = reference.copy()
        cv2.line(before, (220, 330), (270, 350), (230, 230, 230), 7)
        after = before.copy()
        cv2.line(after, (500, 170), (570, 190), (250, 250, 250), 8)
        predict.side_effect = lambda crop: roi_heatmap(crop, (500, 170, .9))

        with patch("app.services.vision.registration.cv2.warpPerspective", wraps=cv2.warpPerspective) as warp:
            result = score_throw(before, after, self.points, reference, matrix=saved)

        self.assertEqual(result["field"], "T20")
        image_warps = [call for call in warp.call_args_list if call.args[0].shape[:2] == before.shape[:2]]
        self.assertEqual(len(image_warps), 6)
        for call in image_warps:
            np.testing.assert_array_equal(call.args[1], saved)
        recompute.assert_not_called()

    @patch("app.services.vision.dart_roi.predict_heatmap")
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

    @patch("app.services.vision.dart_roi.describe_dart_shape")
    @patch("app.services.analysis_service.board_changes")
    @patch("app.services.vision.dart_roi.predict_heatmap")
    def test_retries_wider_roi_and_rejects_strong_off_axis_peak(self, predict, changes, shape):
        before = np.zeros((768, 1024, 3), dtype=np.uint8)
        after = before.copy()
        after[5, 5] = 100
        mask = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.uint8)
        mask[158:166, 380:400] = 255
        changes.return_value = (mask, mask.copy())
        shape.return_value = DartShape(np.float32([[389, 160], [426, 160]]), (389, 160), (426, 160), 1.0)
        predict.side_effect = lambda crop: roi_heatmap(
            crop, (747, 228, .99), *(((745, 218, .80),) if crop.shape[0] == 384 else ()),
        )
        result = score_throw(before, after, self.points)
        self.assertEqual([call.args[0].shape[0] for call in predict.call_args_list], [256, 384])
        self.assertEqual((result["field"], result["score"], result["tipSource"]), ("S4", 4, "model"))
        self.assertIn("offDartAxis", [candidate["rejected"] for candidate in result["candidates"]])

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
