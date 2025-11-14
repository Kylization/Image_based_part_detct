"""CLI script for preparing YOLO dataset splits."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.utils.dataset import DatasetConfig, DatasetSplit, render_yaml, validate_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path to write the dataset YAML file")
    parser.add_argument("train_images", type=Path, help="Directory with training images")
    parser.add_argument("train_labels", type=Path, help="Directory with training labels")
    parser.add_argument("val_images", type=Path, help="Directory with validation images")
    parser.add_argument("val_labels", type=Path, help="Directory with validation labels")
    parser.add_argument("--test-images", type=Path, default=None)
    parser.add_argument("--test-labels", type=Path, default=None)
    parser.add_argument("--names-file", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_split = DatasetSplit(images=args.train_images, labels=args.train_labels)
    val_split = DatasetSplit(images=args.val_images, labels=args.val_labels)
    test_split = None
    if args.test_images and args.test_labels:
        test_split = DatasetSplit(images=args.test_images, labels=args.test_labels)

    for split in (train_split, val_split) + ((test_split,) if test_split else ()):  # type: ignore
        validate_split(split)

    config = DatasetConfig(
        train=train_split,
        val=val_split,
        test=test_split,
        names_file=args.names_file,
    )

    yaml_str = render_yaml(config)
    args.output.write_text(yaml_str)


if __name__ == "__main__":
    main()

