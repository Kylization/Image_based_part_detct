"""Training utilities for YOLO-based image recognition models.

This module wires together dataset preparation, model configuration,
and the training loop built on top of the `ultralytics` YOLO interface.
Only lightweight placeholders are implemented so the project layout
is ready for concrete business logic.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class TrainingConfig:
    """Configuration values required for YOLO training."""

    data_yaml: Path
    model: str = "yolov8n.pt"
    epochs: int = 100
    batch_size: int = 16
    img_size: int = 640
    project_dir: Path = Path("runs/train")
    name: str = "exp"


class YOLOTrainer:
    """Wrapper around the Ultralytics YOLO trainer.

    The class exposes a slim API so higher-level scripts can trigger
    training without depending directly on the third-party package.
    """

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def train(self, overrides: Optional[Dict[str, Any]] = None) -> None:
        """Launch a YOLO training run with optional override parameters.

        The actual call to the `YOLO` class is intentionally lazy to
        avoid import errors when the optional dependency is not installed
        yet. Replace the placeholder implementation with the production
        training logic once dependencies are available.
        """

        overrides = overrides or {}
        try:
            from ultralytics import YOLO  # type: ignore
        except ModuleNotFoundError as exc:  # pragma: no cover - placeholder behavior
            raise RuntimeError(
                "Ultralytics YOLO is not installed. Install it with `pip install ultralytics`."
            ) from exc

        model = YOLO(self.config.model)
        model.train(
            data=str(self.config.data_yaml),
            epochs=self.config.epochs,
            batch=self.config.batch_size,
            imgsz=self.config.img_size,
            project=str(self.config.project_dir),
            name=self.config.name,
            **overrides,
        )

