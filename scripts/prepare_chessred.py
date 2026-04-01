#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from live_chess.constants import DEFAULT_CUSTOM_ROOT, DEFAULT_RAW_ROOT, DEFAULT_YOLO_ROOT
from live_chess.datasets.prepare import PrepareConfig, prepare_piece_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect and convert a raw chess dataset into a YOLO26-ready piece detection dataset."
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_YOLO_ROOT)
    parser.add_argument("--custom-root", type=Path, default=DEFAULT_CUSTOM_ROOT)
    parser.add_argument("--include-custom", action="store_true")
    parser.add_argument("--copy-mode", choices=("copy", "symlink"), default="symlink")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    summary = prepare_piece_dataset(
        PrepareConfig(
            raw_root=args.raw_root,
            output_root=args.output_root,
            custom_root=args.custom_root,
            include_custom=args.include_custom,
            copy_mode=args.copy_mode,
            dry_run=args.dry_run,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
        )
    )

    logging.info("")
    logging.info("Preparation summary")
    logging.info("Output root: %s", summary.output_root.resolve())
    for split, count in summary.image_counts.items():
        logging.info("Images [%s]: %s", split, count)
    for split, count in summary.box_counts.items():
        logging.info("Boxes  [%s]: %s", split, count)
    logging.info("Class counts:")
    for class_name, count in summary.class_counts.items():
        logging.info("  %s: %s", class_name, count)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

