from unittest import TestCase

import cv2
import numpy as np

from app.services.vision.dart_detector import find_new_tip
from app.services.vision.dart_geometry import board_changes, estimate_tip_from_shape


class DartGeometryTest(TestCase):
    def test_exposure_shift_is_removed_before_measuring_changes(self):
        before = np.full((100, 100, 3), (30, 60, 90), dtype=np.uint8)
        changed, evidence = board_changes(before, before + 34, np.ones((100, 100), dtype=bool))

        self.assertFalse(changed.any())
        self.assertFalse(evidence.any())

    def test_changes_can_be_visible_in_color_without_grayscale_contrast(self):
        before = np.full((100, 100, 3), (200, 0, 0), dtype=np.uint8)
        after = before.copy()
        after[30:38, 20:80] = (0, 0, 76)
        changed, _ = board_changes(before, after, np.ones((100, 100), dtype=bool))

        self.assertGreater(cv2.countNonZero(changed), 300)

    def test_shape_estimate_distinguishes_a_tip_from_an_outer_flight(self):
        changed = np.zeros((512, 512), dtype=np.uint8)
        cv2.line(changed, (285, 250), (496, 250), 255, 3)
        cv2.ellipse(changed, (485, 250), (22, 16), 0, 0, 360, 255, -1)

        tip = estimate_tip_from_shape(changed, changed, 217.6)

        self.assertIsNotNone(tip)
        np.testing.assert_allclose(tip, (285, 250), atol=5)

    def test_new_tip_can_be_close_to_an_earlier_dart(self):
        before = np.zeros((512, 512), dtype=np.float32)
        before[250, 250] = 0.9
        after = before.copy()
        after[250, 259] = 0.85
        changed = np.zeros((512, 512), dtype=np.uint8)
        changed[247:254, 258:275] = 255

        peak, reason = find_new_tip(before, after, np.ones((512, 512), dtype=bool), changed)

        self.assertIsNone(reason)
        self.assertEqual(peak[:2], (259, 250))

    def test_stronger_old_and_unrelated_peaks_do_not_hide_a_weak_new_tip(self):
        before = np.zeros((512, 512), dtype=np.float32)
        before[250, 250] = 0.95
        after = before.copy()
        after[300, 300] = 0.98
        after[250, 275] = 0.20
        changed = np.zeros_like(before, dtype=np.uint8)
        changed[247:254, 250:290] = 255

        peak, reason = find_new_tip(before, after, np.ones_like(before, dtype=bool), changed)

        self.assertIsNone(reason)
        self.assertEqual(peak[:2], (275, 250))

    def test_two_comparable_weak_peaks_leave_the_throw_uncertain(self):
        before = np.zeros((512, 512), dtype=np.float32)
        after = before.copy()
        after[250, 250] = 0.22
        after[250, 275] = 0.19
        changed = np.zeros_like(before, dtype=np.uint8)
        changed[247:254, 250:290] = 255

        peak, reason = find_new_tip(before, after, np.ones_like(before, dtype=bool), changed)

        self.assertIsNone(peak)
        self.assertEqual(reason, "multipleCandidateTips")
