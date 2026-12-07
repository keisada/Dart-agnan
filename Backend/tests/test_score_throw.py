from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from app.services.analysis_service import score_throw
from app.services.vision.dart_detector import estimate_alignment
from app.services.vision.dart_tip_model import TARGET_SIZE


class ScoreThrowTest(TestCase):
    points = [[500, 50], [900, 350], [500, 650], [100, 350]]

    @patch("app.services.analysis_service.predict_heatmap")
    @patch("app.services.analysis_service.estimate_alignment")
    def test_picks_new_tip_and_projects_it_back_to_the_after_image(self, align, predict):
        before = np.full((768, 1024, 3), 90, dtype=np.uint8)
        cv2.line(before, (218, 330), (265, 348), (230, 230, 230), 7)
        after_scene = before.copy()
        cv2.circle(after_scene, (225, 332), 9, (20, 20, 20), -1)
        cv2.line(after_scene, (500, 170), (570, 190), (250, 250, 250), 8)
        camera_motion = np.array([[1.0, 0.02, 12], [-0.015, 1.0, 8], [0.00004, -0.00002, 1.0]])
        after = cv2.warpPerspective(after_scene, camera_motion, (1024, 768))
        align.return_value = (camera_motion, 100, 95)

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
        expected = camera_motion @ np.array([500.4485294118, 169.7297794118, 1.0])
        self.assertAlmostEqual(result["imageHit"]["x"], expected[0] / expected[2], places=6)
        self.assertAlmostEqual(result["imageHit"]["y"], expected[1] / expected[2], places=6)

    @patch("app.services.analysis_service.predict_heatmap")
    @patch("app.services.analysis_service.estimate_alignment")
    def test_visible_change_without_a_reliable_tip_has_no_score(self, align, predict):
        before = np.zeros((768, 1024, 3), dtype=np.uint8)
        after = before.copy()
        cv2.line(after, (500, 170), (570, 190), (250, 250, 250), 8)
        align.return_value = (np.eye(3), 100, 95)
        predict.return_value = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)

        result = score_throw(before, after, self.points)

        self.assertFalse(result["detected"])
        self.assertEqual(result["detectionStatus"], "uncertain")
        self.assertEqual(result["detectionReason"], "tipNotLocalized")
        self.assertIsNone(result["score"])

    @patch("app.services.analysis_service.predict_heatmap")
    @patch("app.services.analysis_service.estimate_alignment")
    def test_reference_corrects_a_shifted_baseline_on_later_throws(self, align, predict):
        reference = np.full((768, 1024, 3), 90, dtype=np.uint8)
        shift = np.float64([[1, 0, 40], [0, 1, 30], [0, 0, 1]])
        before = cv2.warpPerspective(reference, shift, (1024, 768))
        after = before.copy()
        cv2.line(after, (540, 200), (610, 220), (250, 250, 250), 8)
        align.side_effect = [(shift, 100, 95), (np.eye(3), 100, 95)]
        empty = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)
        hit = empty.copy()
        hit[125, 256] = 0.9
        predict.side_effect = [empty, hit]

        result = score_throw(before, after, self.points, reference)

        self.assertEqual(result["field"], "T20")
        self.assertAlmostEqual(result["imageHit"]["x"], 540.45, places=2)
        self.assertAlmostEqual(result["imageHit"]["y"], 199.73, places=2)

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
