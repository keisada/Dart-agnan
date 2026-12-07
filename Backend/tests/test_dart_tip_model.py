from unittest import TestCase

import numpy as np

from app.services.vision.dart_tip_model import TARGET_SIZE, interpret_heatmap


class DartTipPredictionTest(TestCase):
    def setUp(self):
        self.heatmap = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)

    def test_weak_peak_does_not_return_a_tip(self):
        self.heatmap[100, 100] = 0.1

        prediction = interpret_heatmap(self.heatmap)

        self.assertEqual(prediction.status, "uncertain")
        self.assertEqual(prediction.reason, "weakPeaks")
        self.assertEqual(prediction.peaks, ())

    def test_four_strong_peaks_leave_the_turn_uncertain(self):
        self.heatmap[100, [100, 150, 200, 250]] = 0.8

        prediction = interpret_heatmap(self.heatmap)

        self.assertEqual(prediction.status, "uncertain")
        self.assertEqual(prediction.reason, "tooManyPeaks")
        self.assertEqual(prediction.peaks, ())

    def test_flat_visible_area_does_not_fabricate_tip_positions(self):
        self.heatmap[80:160, 80:160] = 0.8
        valid = self.heatmap > 0

        prediction = interpret_heatmap(self.heatmap, valid)

        self.assertEqual(prediction.status, "uncertain")
        self.assertEqual(prediction.reason, "flatHeatmap")
        self.assertEqual(prediction.peaks, ())
