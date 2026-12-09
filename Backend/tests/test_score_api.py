from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.services.vision.dart_tip_model import TARGET_SIZE
from app.services.vision.perspective import normalize_board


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

    def test_shifted_sample_image_has_no_new_dart_after_alignment(self):
        translation = np.float32([[1, 0, 11], [0, 1, -8]])
        shifted = cv2.warpAffine(self.image, translation, self.size)
        _, encoded = cv2.imencode(".png", shifted)

        response = self.score(after=("after.png", encoded.tobytes(), "image/png"))

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["detectionStatus"], "noNewDart", response.text)

    @patch("app.services.analysis_service.predict_heatmap")
    def test_scored_throw_response_on_sample_with_a_weak_new_peak(self, predict):
        _, matrix = normalize_board(self.image, self.points)
        point = np.float64([[[500.4765625, 244.6171875]]])
        x, y = cv2.perspectiveTransform(point, np.linalg.inv(matrix))[0, 0].round().astype(int)
        marked = self.image.copy()
        cv2.line(marked, (x, y), (x + 80, y + 20), (255, 255, 255), 12)
        _, encoded = cv2.imencode(".png", marked)
        empty = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)
        hit = empty.copy()
        hit[125, 256] = 0.20
        predict.side_effect = [empty, hit]

        response = self.score(after=("after.png", encoded.tobytes(), "image/png"))

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertTrue(result["detected"], response.text)
        self.assertEqual(result["tipSource"], "model")
        self.assertAlmostEqual(result["peakStrength"], 0.20)
        self.assertEqual((result["sector"], result["multiplier"], result["score"]), (20, 3, 60))
        self.assertAlmostEqual(result["imageHit"]["x"], x, delta=1.5)
        self.assertAlmostEqual(result["imageHit"]["y"], y, delta=1.5)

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

    def test_unalignable_image_returns_422(self):
        _, encoded = cv2.imencode(".png", np.zeros_like(self.image))
        response = self.score(after=("unrelated.png", encoded.tobytes(), "image/png"))

        self.assertEqual(response.status_code, 422, response.text)

    def test_batch_uses_saved_homography_and_requires_matching_camera_metadata(self):
        source = "lens=back;raw=1920x1080;rotation=90;format=yuv420;crop=full;zoom=1"
        response = self.client.post("/api/calibrate", json={
            "imageWidth": self.size[0], "imageHeight": self.size[1],
            "points": [{"x": x, "y": y} for x, y in self.points], "cameraFrame": source,
        })
        self.assertEqual(response.status_code, 200, response.text)
        calibration_id = response.json()["calibrationId"]
        self.assertEqual(self.score(calibration_id=calibration_id).status_code, 409)

        image = ("frame.jpg", self.photo, "image/jpeg")
        files = [("before", image), ("after", image), ("additionalFrames", image), ("additionalFrames", image)]
        response = self.client.post("/api/score", files=files, data={
            "calibrationId": calibration_id, "cameraFrame": source,
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["framesAnalyzed"], 3)
        self.assertEqual(response.json()["detectionStatus"], "noNewDart")
