"""Dataset utilities for preparing YOLO-friendly annotations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class DatasetSplit:
    """Paths pointing to images and label files for a dataset split."""

    images: Path
    labels: Path


@dataclass
class DatasetConfig:
    """Configuration for a YOLO dataset YAML description."""

    train: DatasetSplit
    val: DatasetSplit
    test: DatasetSplit | None = None
    names_file: Path | None = None


def render_yaml(config: DatasetConfig) -> str:
    """Render a YOLO dataset configuration file in YAML format."""

    lines = ["path: ."]
    lines.append(f"train: {config.train.images}")
    lines.append(f"val: {config.val.images}")
    if config.test:
        lines.append(f"test: {config.test.images}")
    if config.names_file:
        lines.append(f"names: {config.names_file}")
    return "\n".join(lines) + "\n"


def validate_split(split: DatasetSplit) -> None:
    """Ensure the YOLO dataset split directory structure exists."""

    for path in (split.images, split.labels):
        if not path.exists():
            raise FileNotFoundError(f"Expected path does not exist: {path}")
        if not path.is_dir():
            raise NotADirectoryError(f"Expected a directory: {path}")


def iter_image_files(directory: Path) -> Iterable[Path]:
    """Yield image files from a directory, supporting typical extensions."""

    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    for path in directory.iterdir():
        if path.suffix.lower() in supported_exts:
            yield path

