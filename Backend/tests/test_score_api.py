import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.services.vision.dart_geometry import DartShape
from app.services.vision.dart_tip_model import TARGET_SIZE
from app.services.vision.perspective import normalize_board
from roi_fixtures import roi_heatmap


class ScoreApiTest(TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "data" / "dartboard.jpg"
        cls.photo = path.read_bytes()
        cls.image = cv2.imread(str(path))

    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.enterContext(patch("app.routers.analysis.CALIBRATION_DIR", Path(temp)))
        self.client = self.enterContext(TestClient(app))
        height, width = self.image.shape[:2]
        self.size = (width, height)
        self.points = [(470, 498), (861, 910), (477, 1320), (200, 922)]
        response = self.client.post("/api/calibrate", json={
            "imageWidth": width,
            "imageHeight": height,
            "points": [{"x": x, "y": y} for x, y in self.points],
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.calibration_id = response.json()["calibrationId"]

    def score(self, *, before=None, after=None, calibration_id=None):
        files = {
            "before": ("before.jpg", self.photo, "image/jpeg") if before is None else before,
            "after": ("after.jpg", self.photo, "image/jpeg") if after is None else after,
        }
        return self.client.post(
            "/api/score", files=files,
            data={"calibrationId": self.calibration_id if calibration_id is None else calibration_id},
        )

    def test_identical_sample_images_have_no_new_dart(self):
        response = self.score()

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["calibrationId"], self.calibration_id)
        self.assertFalse(result["detected"])
        self.assertEqual(result["detectionStatus"], "noNewDart")
        self.assertIsNone(result["hit"])
        self.assertIsNone(result["score"])

    def test_clear_endpoint_reports_empty_separately_from_throw_status(self):
        file = ("board.jpg", self.photo, "image/jpeg")
        response = self.client.post(
            "/api/check-clear", files={"reference": file, "current": file},
            data={"calibrationId": self.calibration_id},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {
            "success": True, "calibrationId": self.calibration_id,
            "boardStatus": "empty", "reason": "identicalToCalibration",
        })

    def test_lighting_change_does_not_require_recalibration(self):
        exposed = cv2.add(self.image, (6, 6, 6, 0))
        _, encoded = cv2.imencode(".png", exposed)

        response = self.score(after=("after.png", encoded.tobytes(), "image/png"))

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["detectionStatus"], "noNewDart", response.text)

    @patch("app.services.vision.dart_roi.describe_dart_shape")
    @patch("app.services.vision.dart_roi.predict_heatmap")
    def test_scored_throw_response_on_sample_with_a_weak_new_peak(self, predict, describe):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict("os.environ", {"DART_DEBUG_DIR": str(directory)}))
        _, matrix = normalize_board(self.image, self.points)
        point = np.float64([[[500.4765625, 244.6171875]]])
        x, y = cv2.perspectiveTransform(point, np.linalg.inv(matrix))[0, 0].round().astype(int)
        marked = self.image.copy()
        cv2.line(marked, (x, y), (x + 80, y + 20), (255, 255, 255), 12)
        _, encoded = cv2.imencode(".png", marked)
        tip, flight = (256, 125), (296, 135)
        describe.return_value = DartShape(np.float32([tip, flight]), tip, flight, 0.9)
        predict.side_effect = lambda crop: roi_heatmap(crop, (x, y, .20))

        response = self.score(after=("after.png", encoded.tobytes(), "image/png"))

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertTrue(result["detected"], response.text)
        self.assertEqual(result["tipSource"], "model")
        self.assertAlmostEqual(result["peakStrength"], 0.20)
        self.assertEqual((result["sector"], result["multiplier"], result["score"]), (20, 3, 60))
        self.assertAlmostEqual(result["imageHit"]["x"], x, delta=1.5)
        self.assertAlmostEqual(result["imageHit"]["y"], y, delta=3)
        (trace,) = directory.iterdir()
        roi = json.loads((trace / "after_0_roi256.json").read_text(encoding="utf-8"))
        left, top, width, height = roi["cropXYWH"]
        self.assertEqual((width, height), (256, 256))
        expected = cv2.resize(marked[top:top + height, left:left + width],
                              (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(cv2.imread(str(trace / "after_0_roi256_unet_input.png")), expected)
        self.assertAlmostEqual(float(np.load(trace / "after_0_roi256_heatmap.npy").max()), 0.20)
        self.assertTrue((trace / "after_0_silhouette.png").is_file())
        self.assertTrue((trace / "after_0_roi256_rect.png").is_file())
        self.assertTrue((trace / "after_0_selected_tip.png").is_file())
        self.assertFalse(list(trace.glob("before_unet*")))
        decisions = json.loads((trace / "after_0_candidate_decisions.json").read_text(encoding="utf-8"))
        selected = [candidate for candidate in decisions["candidates"] if candidate["decision"] == "accepted"]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["imageHit"], result["imageHit"])

    @patch("app.services.vision.dart_roi.describe_dart_shape")
    @patch("app.services.vision.dart_roi.predict_heatmap")
    def test_score_serializes_geometric_candidate_with_numpy_confidence(self, predict, describe):
        tip = (256, 125)
        flight = (296, 135)
        describe.return_value = DartShape(np.float32([tip, flight]), tip, flight, np.float32(0.75))
        predict.return_value = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)

        _, matrix = normalize_board(self.image, self.points)
        model_points = np.float64([[tip, flight]])
        board_points = (model_points + 0.5) * (1000 / TARGET_SIZE) - 0.5
        start, end = cv2.perspectiveTransform(board_points, np.linalg.inv(matrix))[0].round().astype(int)
        marked = self.image.copy()
        cv2.line(marked, tuple(start), tuple(end), (255, 255, 255), 12)
        _, encoded = cv2.imencode(".png", marked)

        self.client = self.enterContext(TestClient(app, raise_server_exceptions=False))
        response = self.score(after=("after.png", encoded.tobytes(), "image/png"))

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["tipSource"], "geometry")
        self.assertEqual(len(result["candidates"]), 1)
        candidate = result["candidates"][0]
        self.assertEqual(candidate["tipSource"], "geometry")
        self.assertIsInstance(candidate["confidence"], float)
        self.assertAlmostEqual(candidate["confidence"], 0.59, places=6)
        self.assertEqual(result["confidence"], candidate["confidence"])

    @patch("app.routers.analysis.analyze_board")
    def test_analysis_serializes_nested_numpy_arrays_and_scalars(self, analyze):
        analyze.return_value = {
            "darts": [{
                "confidence": np.float32(0.625),
                "coordinates": np.array([[np.int64(10), np.float32(20.5)]], dtype=object),
                "metadata": [{"accepted": np.bool_(True)}],
            }],
        }

        response = self.client.post(
            "/api/analyze",
            files={"file": ("board.jpg", self.photo, "image/jpeg")},
            data={"calibrationId": self.calibration_id},
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["darts"], [{
            "confidence": 0.625,
            "coordinates": [[10, 20.5]],
            "metadata": [{"accepted": True}],
        }])

    def test_invalid_images_are_rejected(self):
        for field in ("before", "after"):
            with self.subTest(field=field):
                response = self.score(**{field: ("broken.jpg", b"not an image", "image/jpeg")})
                self.assertEqual(response.status_code, 400, response.text)
        response = self.score(after=("unsupported.gif", b"invalid", "image/gif"))
        self.assertEqual(response.status_code, 415, response.text)

    def test_mismatched_resolution_is_rejected(self):
        _, encoded = cv2.imencode(".png", cv2.resize(self.image, (540, 960)))
        response = self.score(after=("smaller.png", encoded.tobytes(), "image/png"))

        self.assertEqual(response.status_code, 400, response.text)

    def test_malformed_and_unknown_calibration_ids(self):
        self.assertEqual(self.score(calibration_id="invalid").status_code, 400)
        self.assertEqual(self.score(calibration_id=uuid4().hex).status_code, 404)

    def test_occluded_image_has_no_score_and_does_not_require_recalibration(self):
        _, encoded = cv2.imencode(".png", np.zeros_like(self.image))
        response = self.score(after=("unrelated.png", encoded.tobytes(), "image/png"))

        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(response.json()["score"])
        self.assertNotEqual(response.json()["detectionReason"], "cameraMoved")

    def test_game_scores_only_before_after_and_compares_actual_camera_geometry(self):
        source = "lens=back;raw=1920x1080;rotation=90;format=yuv420;crop=full;zoom=1"
        response = self.client.post("/api/calibrate", json={
            "imageWidth": self.size[0], "imageHeight": self.size[1],
            "points": [{"x": x, "y": y} for x, y in self.points], "cameraFrame": source,
        })
        self.assertEqual(response.status_code, 200, response.text)
        calibration_id = response.json()["calibrationId"]
        self.assertEqual(self.score(calibration_id=calibration_id).status_code, 200)

        image = ("frame.jpg", self.photo, "image/jpeg")
        extra = ("unused.jpg", b"should not be decoded", "image/jpeg")
        files = [("before", image), ("after", image), ("additionalFrames", extra)]
        response = self.client.post("/api/score", files=files, data={
            "calibrationId": calibration_id,
            "cameraFrame": "zoom=1.0;crop=full;rotation=090;raw=1920x1080;lens=back;format=bgra8888",
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["framesAnalyzed"], 1)
        self.assertEqual(response.json()["detectionStatus"], "noNewDart")

        for expected, received in [("rotation=90", "rotation=270"), ("lens=back", "lens=wide"), ("crop=full", "crop=center"), ("zoom=1", "zoom=2"), ("raw=1920x1080", "raw=1280x720")]:
            with self.subTest(field=received):
                response = self.client.post("/api/score", files=files, data={
                    "calibrationId": calibration_id, "cameraFrame": source.replace(expected, received),
                })
                self.assertEqual(response.status_code, 409, response.text)
                self.assertIn(received.split("=")[1], response.json()["detail"])

    def test_score_trace_contains_uploaded_bytes_and_http_result(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict("os.environ", {"DART_DEBUG_DIR": str(directory)}))
        _, encoded = cv2.imencode(".png", self.image)
        after = encoded.tobytes()

        response = self.score(after=("frame.png", after, "image/png"))

        self.assertEqual(response.status_code, 200, response.text)
        (trace,) = directory.iterdir()
        self.assertEqual((trace / "before_input.jpg").read_bytes(), self.photo)
        self.assertEqual((trace / "after_input.png").read_bytes(), after)
        saved = json.loads((trace / "response.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, {"httpStatus": 200, **response.json()})
