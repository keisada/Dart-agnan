from unittest import TestCase
from unittest.mock import patch

import numpy as np

from app.services.analysis_service import analyze_board
from app.services.vision.dart_tip_model import TARGET_SIZE


class AnalyzeBoardTest(TestCase):
    def setUp(self):
        self.image = np.zeros((768, 1024, 3), dtype=np.uint8)
        self.calibration_points = [[500, 50], [900, 350], [500, 650], [100, 350]]
        self.heatmap = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)

    @patch("app.services.analysis_service.predict_heatmap")
    def test_scores_three_peaks_in_normalized_coordinates(self, predict_heatmap):
        self.heatmap[0, 256] = 0.99  # Warp padding outside the source photo.
        self.heatmap[125, 256] = 0.9
        self.heatmap[126, 260] = 0.8  # Nearby secondary peak of the same dart.
        self.heatmap[256, 466] = 0.7
        self.heatmap[256, 497] = 0.6
        predict_heatmap.return_value = self.heatmap

        result = analyze_board(self.image, self.calibration_points)

        self.assertEqual(predict_heatmap.call_args.args[0].shape, (1000, 1000, 3))
        self.assertTrue(result["calibrated"])
        self.assertEqual(result["scoringCalibration"], "standardRadii")
        self.assertEqual(result["detectionStatus"], "detected")
        self.assertEqual(result["dartsDetected"], 3)
        self.assertEqual([dart["field"] for dart in result["darts"]], ["T20", "D6", "MISS"])
        self.assertEqual(result["totalScore"], 72)

        impact = result["darts"][0]["impact"]
        self.assertAlmostEqual(impact["x"], 500.45, places=2)
        self.assertAlmostEqual(impact["y"], 169.73, places=2)

    @patch("app.services.analysis_service.predict_heatmap")
    def test_no_peaks_produces_an_empty_turn(self, predict_heatmap):
        predict_heatmap.return_value = self.heatmap

        result = analyze_board(self.image, self.calibration_points)

        self.assertEqual(result["detectionStatus"], "noDarts")
        self.assertEqual(result["dartsDetected"], 0)
        self.assertEqual(result["darts"], [])
        self.assertEqual(result["totalScore"], 0)

    @patch("app.services.analysis_service.predict_heatmap")
    def test_weak_peak_does_not_finalize_a_partial_score(self, predict_heatmap):
        self.heatmap[125, 256] = 0.9
        self.heatmap[256, 466] = 0.25
        predict_heatmap.return_value = self.heatmap

        result = analyze_board(self.image, self.calibration_points)

        self.assertEqual(result["detectionStatus"], "uncertain")
        self.assertEqual(result["detectionReason"], "weakPeaks")
        self.assertEqual(result["dartsDetected"], 1)
        self.assertEqual(result["darts"][0]["field"], "T20")
        self.assertIsNone(result["totalScore"])
