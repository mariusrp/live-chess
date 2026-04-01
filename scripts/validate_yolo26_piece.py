#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from live_chess.config import resolve_path
from live_chess.constants import PROJECT_ROOT
from live_chess.runtime import configure_ultralytics_environment

configure_ultralytics_environment()

from ultralytics import YOLO


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a trained YOLO26 chess piece detector.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_ROOT / "runs" / "train" / "yolo26-piece" / "weights" / "best.pt",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "yolo_piece" / "dataset.yaml",
    )
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs" / "val")
    parser.add_argument("--name", type=str, default="yolo26-piece")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    model = YOLO(str(resolve_path(args.weights, base=PROJECT_ROOT)))
    model.val(
        data=str(resolve_path(args.data, base=PROJECT_ROOT)),
        imgsz=args.imgsz,
        batch=args.batch,
        split=args.split,
        project=str(resolve_path(args.project, base=PROJECT_ROOT)),
        name=args.name,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
