"""Evaluate YOLO model predictions on a labeled dataset."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Directory containing prediction files")
    parser.add_argument("ground_truth", type=Path, help="Directory containing ground-truth labels")
    return parser.parse_args()


def iter_label_files(directory: Path) -> Iterable[Path]:
    for path in directory.glob("*.txt"):
        yield path


def main() -> None:
    args = parse_args()
    preds = list(iter_label_files(args.predictions))
    gts = list(iter_label_files(args.ground_truth))

    print(f"Found {len(preds)} prediction files and {len(gts)} ground-truth files.")
    print("Implement metrics computation such as mAP here.")


if __name__ == "__main__":
    main()

