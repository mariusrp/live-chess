from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PIECE_CLASSES = [
    "white-king",
    "white-queen",
    "white-rook",
    "white-bishop",
    "white-knight",
    "white-pawn",
    "black-king",
    "black-queen",
    "black-rook",
    "black-bishop",
    "black-knight",
    "black-pawn",
]

CLASS_TO_ID = {name: index for index, name in enumerate(PIECE_CLASSES)}
SUPPORTED_SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "chessred"
DEFAULT_CUSTOM_ROOT = PROJECT_ROOT / "data" / "raw" / "custom_images"
DEFAULT_YOLO_ROOT = PROJECT_ROOT / "data" / "yolo_piece"

