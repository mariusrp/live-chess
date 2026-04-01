from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class NormalizedBox:
    class_name: str
    x_center: float
    y_center: float
    width: float
    height: float


@dataclass(frozen=True)
class DetectionSample:
    source_name: str
    image_path: Path
    split: str | None
    boxes: list[NormalizedBox] = field(default_factory=list)


@dataclass(frozen=True)
class AdapterInspection:
    adapter_name: str
    notes: list[str]


@dataclass(frozen=True)
class PreparedDatasetSummary:
    adapter_summaries: list[AdapterInspection]
    image_counts: dict[str, int]
    box_counts: dict[str, int]
    class_counts: dict[str, int]
    output_root: Path

