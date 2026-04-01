#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from live_chess.config import load_yaml, resolve_path
from live_chess.constants import PROJECT_ROOT
from live_chess.runtime import configure_ultralytics_environment

configure_ultralytics_environment()

from ultralytics import YOLO


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a YOLO26 chess piece detector.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "train" / "yolo26_piece.yaml")
    parser.add_argument("--model", type=str)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--name", type=str)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--device", type=str)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_yaml(args.config)

    overrides: dict[str, Any] = {}
    for key in ("model", "epochs", "imgsz", "batch", "workers", "name", "device"):
        value = getattr(args, key)
        if value is not None:
            overrides[key] = value

    if args.data is not None:
        overrides["data"] = str(resolve_path(args.data, base=PROJECT_ROOT))
    elif "data" in config:
        overrides["data"] = str(resolve_path(Path(str(config["data"])), base=PROJECT_ROOT))

    if args.project is not None:
        overrides["project"] = str(resolve_path(args.project, base=PROJECT_ROOT))
    elif "project" in config:
        overrides["project"] = str(resolve_path(Path(str(config["project"])), base=PROJECT_ROOT))

    train_kwargs = {**config, **overrides}
    model_name = str(train_kwargs.pop("model"))
    model = YOLO(model_name)
    model.train(**train_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
