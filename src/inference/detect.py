"""Inference helpers for running YOLO object detection on images."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List


class YOLODetector:
    """Run inference with a pretrained YOLO model."""

    def __init__(self, model_path: Path | str) -> None:
        self.model_path = Path(model_path)
        self._model = None

    def _load_model(self) -> None:
        if self._model is None:
            try:
                from ultralytics import YOLO  # type: ignore
            except ModuleNotFoundError as exc:  # pragma: no cover - placeholder behavior
                raise RuntimeError(
                    "Ultralytics YOLO is not installed. Install it with `pip install ultralytics`."
                ) from exc

            self._model = YOLO(str(self.model_path))

    def predict(self, images: Path | str | Iterable[Path | str]) -> List[object]:
        """对一张或多张图像运行推理并返回 YOLO 预测结果。"""

        self._load_model()
        assert self._model is not None  # for type checkers

        if isinstance(images, (str, Path)):
            image_iterable: Iterable[Path | str] = [images]
        else:
            image_iterable = images

        results: List[object] = []
        for image in image_iterable:
            results.append(self._model(str(image)))
        return results

