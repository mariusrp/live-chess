from __future__ import annotations

import hashlib
import logging
import os
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from live_chess.config import dump_yaml
from live_chess.constants import CLASS_TO_ID, DEFAULT_CUSTOM_ROOT, DEFAULT_RAW_ROOT, DEFAULT_YOLO_ROOT, PIECE_CLASSES, SUPPORTED_SPLITS
from live_chess.datasets.adapters import DatasetAdapterError, load_dataset_from_root
from live_chess.datasets.schemas import AdapterInspection, DetectionSample, PreparedDatasetSummary

CopyMode = Literal["copy", "symlink"]


@dataclass(frozen=True)
class PrepareConfig:
    raw_root: Path = DEFAULT_RAW_ROOT
    output_root: Path = DEFAULT_YOLO_ROOT
    custom_root: Path = DEFAULT_CUSTOM_ROOT
    include_custom: bool = False
    copy_mode: CopyMode = "symlink"
    overwrite: bool = True
    dry_run: bool = False
    seed: int = 42
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1


def _ensure_ratios(config: PrepareConfig) -> None:
    total = config.train_ratio + config.val_ratio + config.test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")


def _validate_samples(samples: list[DetectionSample]) -> None:
    for sample in samples:
        for box in sample.boxes:
            if box.class_name not in CLASS_TO_ID:
                raise DatasetAdapterError(f"Unsupported class '{box.class_name}' found in {sample.image_path}.")


def _assign_missing_splits(samples: list[DetectionSample], config: PrepareConfig) -> list[DetectionSample]:
    known: list[DetectionSample] = []
    unknown: list[DetectionSample] = []

    for sample in samples:
        if sample.split in SUPPORTED_SPLITS:
            known.append(sample)
        else:
            unknown.append(sample)

    if not unknown:
        return known

    randomizer = random.Random(config.seed)
    shuffled = list(unknown)
    randomizer.shuffle(shuffled)

    total = len(shuffled)
    train_cutoff = int(total * config.train_ratio)
    val_cutoff = train_cutoff + int(total * config.val_ratio)

    reassigned: list[DetectionSample] = []
    for index, sample in enumerate(shuffled):
        if index < train_cutoff:
            split = "train"
        elif index < val_cutoff:
            split = "val"
        else:
            split = "test"
        reassigned.append(
            DetectionSample(
                source_name=sample.source_name,
                image_path=sample.image_path,
                split=split,
                boxes=sample.boxes,
            )
        )

    logging.info("Assigned splits for %s samples that did not have an existing train/val/test split.", len(reassigned))
    return known + reassigned


def _reset_output(output_root: Path) -> None:
    for split in SUPPORTED_SPLITS:
        images_dir = output_root / "images" / split
        labels_dir = output_root / "labels" / split
        if images_dir.exists():
            for child in images_dir.iterdir():
                if child.name != ".gitkeep":
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
        if labels_dir.exists():
            for child in labels_dir.iterdir():
                if child.name != ".gitkeep":
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()


def _stable_name(sample: DetectionSample) -> str:
    digest = hashlib.sha1(str(sample.image_path).encode("utf-8")).hexdigest()[:10]
    return f"{sample.source_name}__{sample.image_path.stem}__{digest}"


def _materialize_image(source: Path, destination: Path, copy_mode: CopyMode) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()

    if copy_mode == "copy":
        shutil.copy2(source, destination)
        return

    try:
        os.symlink(source.resolve(), destination)
    except OSError:
        logging.warning("Symlink creation failed for %s. Falling back to copy.", source)
        shutil.copy2(source, destination)


def _write_label_file(sample: DetectionSample, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for box in sample.boxes:
        class_id = CLASS_TO_ID[box.class_name]
        lines.append(
            f"{class_id} {box.x_center:.6f} {box.y_center:.6f} {box.width:.6f} {box.height:.6f}"
        )
    destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _write_dataset_yaml(output_root: Path) -> None:
    dump_yaml(
        output_root / "dataset.yaml",
        {
            "path": str(output_root.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {index: name for index, name in enumerate(PIECE_CLASSES)},
        },
    )


def _summarize(samples: list[DetectionSample], inspections: list[AdapterInspection], output_root: Path) -> PreparedDatasetSummary:
    image_counts = Counter(sample.split or "unknown" for sample in samples)
    box_counts = Counter()
    class_counts = Counter()
    for sample in samples:
        split = sample.split or "unknown"
        box_counts[split] += len(sample.boxes)
        class_counts.update(box.class_name for box in sample.boxes)

    return PreparedDatasetSummary(
        adapter_summaries=inspections,
        image_counts=dict(image_counts),
        box_counts=dict(box_counts),
        class_counts={name: class_counts.get(name, 0) for name in PIECE_CLASSES},
        output_root=output_root,
    )


def prepare_piece_dataset(config: PrepareConfig) -> PreparedDatasetSummary:
    _ensure_ratios(config)
    logging.info("Preparing chess piece detection dataset.")
    logging.info("Raw root: %s", config.raw_root.resolve())
    logging.info("Output root: %s", config.output_root.resolve())

    main_samples, main_inspection = load_dataset_from_root(config.raw_root)
    inspections = [main_inspection]
    samples = list(main_samples)

    if config.include_custom and config.custom_root.exists() and any(config.custom_root.iterdir()):
        logging.info("Including custom images from %s", config.custom_root.resolve())
        custom_samples, custom_inspection = load_dataset_from_root(config.custom_root)
        inspections.append(custom_inspection)
        samples.extend(custom_samples)
    elif config.include_custom:
        logging.info("Custom root %s is empty or missing. Skipping custom merge.", config.custom_root.resolve())

    _validate_samples(samples)
    samples = _assign_missing_splits(samples, config)

    summary = _summarize(samples, inspections, config.output_root)
    for inspection in inspections:
        logging.info("Adapter: %s", inspection.adapter_name)
        for note in inspection.notes:
            logging.info("  %s", note)

    if config.dry_run:
        logging.info("Dry run enabled. No files were written.")
        return summary

    if config.overwrite:
        _reset_output(config.output_root)

    for sample in samples:
        if sample.split not in SUPPORTED_SPLITS:
            raise DatasetAdapterError(f"Unexpected split '{sample.split}' after assignment.")
        file_stem = _stable_name(sample)
        image_destination = config.output_root / "images" / sample.split / f"{file_stem}{sample.image_path.suffix.lower()}"
        label_destination = config.output_root / "labels" / sample.split / f"{file_stem}.txt"
        _materialize_image(sample.image_path, image_destination, config.copy_mode)
        _write_label_file(sample, label_destination)

    _write_dataset_yaml(config.output_root)
    return summary

