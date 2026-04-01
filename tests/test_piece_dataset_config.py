from __future__ import annotations

from pathlib import Path

import yaml

from live_chess.constants import PIECE_CLASSES, PROJECT_ROOT


def test_piece_classes_are_stable() -> None:
    assert len(PIECE_CLASSES) == 12
    assert len(set(PIECE_CLASSES)) == 12


def test_dataset_yaml_names_match_piece_classes() -> None:
    dataset_yaml = PROJECT_ROOT / "data" / "yolo_piece" / "dataset.yaml"
    payload = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    names = payload["names"]
    resolved_names = [name for _, name in sorted(names.items(), key=lambda item: int(item[0]))]
    assert resolved_names == PIECE_CLASSES

