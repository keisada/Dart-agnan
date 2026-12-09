import json
import logging
import os
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np


logger = logging.getLogger(__name__)


def _serialize(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


class VisionTrace:
    def __init__(self, path: Path):
        self.path = path

    @classmethod
    def create(cls, directory=None):
        root = directory or os.getenv("DART_DEBUG_DIR")
        if not root:
            return None
        path = Path(root) / uuid4().hex
        try:
            path.mkdir(parents=True)
        except OSError:
            logger.exception("Nie udało się utworzyć katalogu diagnostyki")
            return None
        return cls(path)

    def image(self, name, image):
        try:
            # imencode also supports directories whose names have non-ASCII characters on Windows.
            written, data = cv2.imencode(".png", image)
            if written:
                (self.path / f"{name}.png").write_bytes(data.tobytes())
        except (OSError, cv2.error):
            logger.exception("Nie udało się zapisać obrazu diagnostycznego %s", name)

    def upload(self, name, contents, content_type):
        extension = "jpg" if content_type == "image/jpeg" else "png"
        try:
            (self.path / f"{name}.{extension}").write_bytes(contents)
        except OSError:
            logger.exception("Nie udało się zapisać oryginalnej klatki %s", name)

    def array(self, name, values):
        try:
            np.save(self.path / f"{name}.npy", values, allow_pickle=False)
        except OSError:
            logger.exception("Nie udało się zapisać tablicy diagnostycznej %s", name)

    def metadata(self, name, **details):
        try:
            (self.path / f"{name}.json").write_text(
                json.dumps(details, indent=2, ensure_ascii=False, default=_serialize),
                encoding="utf-8",
            )
            logger.info("Diagnostyka %s %s (%s)", self.path.name, name, details.get("reason", ""))
        except (OSError, TypeError):
            logger.exception("Nie udało się zapisać metadanych diagnostycznych %s", name)
