import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from app.services.analysis_service import check_empty_board
from app.services.vision.diagnostics import VisionTrace
from app.services.vision.registration import warp_board


class BoardClearTest(TestCase):
    def setUp(self):
        self.empty = np.full((1000, 1000, 3), 90, dtype=np.uint8)
        self.matrix = np.eye(3)
        self.enterContext(patch("app.services.analysis_service.predict_heatmap",
                                side_effect=AssertionError("Sprawdzanie pustej tarczy nie używa U-Net")))
        self.remaining = self.empty.copy()
        cv2.line(self.remaining, (430, 312), (480, 321), (235, 235, 235), 7)

    def test_identical_empty_board_returns_explicit_empty_status(self):
        result = check_empty_board(self.empty, self.empty.copy(), matrix=self.matrix)

        self.assertEqual(result, {"boardStatus": "empty", "reason": "identicalToCalibration"})

    def test_partial_removal_keeps_remaining_dart(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            result = check_empty_board(self.empty, self.remaining, matrix=self.matrix, trace=VisionTrace(path))
            log = json.loads((path / "clear_result.json").read_text(encoding="utf-8"))

        self.assertEqual(result, {"boardStatus": "occupied", "reason": "remainingDart"})
        self.assertIn("dartShape", [contour["decision"] for contour in log["contours"]])

    def test_compact_unexplained_change_prevents_empty(self):
        marked = self.empty.copy()
        cv2.circle(marked, (480, 510), 11, (235, 235, 235), -1)

        result = check_empty_board(self.empty, marked, matrix=self.matrix)

        self.assertEqual(result, {"boardStatus": "uncertain", "reason": "residualChange"})

    def test_full_removal_with_exposure_change(self):
        cleared = cv2.add(self.empty, (7, 7, 7, 0))
        partial = check_empty_board(self.empty, self.remaining, matrix=self.matrix)
        result = check_empty_board(self.empty, cleared, matrix=self.matrix)

        self.assertEqual(partial["boardStatus"], "occupied")
        self.assertEqual(result, {"boardStatus": "empty", "reason": "matchesEmptyReference"})
        np.testing.assert_array_equal(self.empty, np.full_like(self.empty, 90))

    def test_thin_51_pixel_edge_residual_is_accepted_but_a_new_line_is_not(self):
        self.empty[:, 500:] = 220
        different = self.empty.copy()
        different[10, 10] = 91
        registered = warp_board(self.empty, self.matrix, 1000, "sift")
        for column, status in ((255, "empty"), (215, "occupied")):
            with self.subTest(column=column):
                mask = np.zeros((512, 512), dtype=np.uint8)
                mask[220:271, column] = 255
                valid = np.ones_like(mask, dtype=bool)
                with patch("app.services.analysis_service._registered_difference",
                           return_value=(registered, (valid, mask, mask))):
                    result = check_empty_board(self.empty, different, matrix=self.matrix)

                self.assertEqual(result["boardStatus"], status)
