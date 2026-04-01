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
    parser = argparse.ArgumentParser(description="Run YOLO26 predictions on a folder of chess images.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_ROOT / "runs" / "train" / "yolo26-piece" / "weights" / "best.pt",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "data" / "yolo_piece" / "images" / "test",
    )
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs" / "predict")
    parser.add_argument("--name", type=str, default="yolo26-piece")
    parser.add_argument("--save-txt", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    model = YOLO(str(resolve_path(args.weights, base=PROJECT_ROOT)))
    model.predict(
        source=str(resolve_path(args.source, base=PROJECT_ROOT)),
        imgsz=args.imgsz,
        conf=args.conf,
        save=True,
        save_txt=args.save_txt,
        project=str(resolve_path(args.project, base=PROJECT_ROOT)),
        name=args.name,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
