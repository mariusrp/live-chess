from __future__ import annotations

import json
import re
import xml.etree.ElementTree as element_tree
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from live_chess.config import load_yaml
from live_chess.constants import CLASS_TO_ID, IMAGE_SUFFIXES, PIECE_CLASSES, SUPPORTED_SPLITS
from live_chess.datasets.schemas import AdapterInspection, DetectionSample, NormalizedBox


class DatasetAdapterError(RuntimeError):
    """Raised when a raw dataset cannot be converted into YOLO piece detection format."""


def _iter_image_files(root: Path) -> Iterable[Path]:
    for suffix in IMAGE_SUFFIXES:
        yield from root.rglob(f"*{suffix}")
        yield from root.rglob(f"*{suffix.upper()}")


def _infer_split(path: Path) -> str | None:
    normalized_parts = [part.lower() for part in path.parts]
    if "train" in normalized_parts:
        return "train"
    if "val" in normalized_parts or "valid" in normalized_parts or "validation" in normalized_parts:
        return "val"
    if "test" in normalized_parts:
        return "test"
    return None


def _sanitize_token(value: str) -> str:
    return re.sub(r"[^a-zA-Z]", "", value).lower()


def canonicalize_piece_name(value: str) -> str:
    if value in CLASS_TO_ID:
        return value

    fen_map = {
        "K": "white-king",
        "Q": "white-queen",
        "R": "white-rook",
        "B": "white-bishop",
        "N": "white-knight",
        "P": "white-pawn",
        "k": "black-king",
        "q": "black-queen",
        "r": "black-rook",
        "b": "black-bishop",
        "n": "black-knight",
        "p": "black-pawn",
    }
    if value in fen_map:
        return fen_map[value]

    alias_map = {
        "whiteking": "white-king",
        "whitequeen": "white-queen",
        "whiterook": "white-rook",
        "whitebishop": "white-bishop",
        "whiteknight": "white-knight",
        "whitehorse": "white-knight",
        "whitepawn": "white-pawn",
        "blackking": "black-king",
        "blackqueen": "black-queen",
        "blackrook": "black-rook",
        "blackbishop": "black-bishop",
        "blackknight": "black-knight",
        "blackhorse": "black-knight",
        "blackpawn": "black-pawn",
        "wk": "white-king",
        "wq": "white-queen",
        "wr": "white-rook",
        "wb": "white-bishop",
        "wn": "white-knight",
        "wp": "white-pawn",
        "bk": "black-king",
        "bq": "black-queen",
        "br": "black-rook",
        "bb": "black-bishop",
        "bn": "black-knight",
        "bp": "black-pawn",
    }

    sanitized = _sanitize_token(value)
    if sanitized in alias_map:
        return alias_map[sanitized]

    tokens = {token for token in re.split(r"[^a-zA-Z]+", value.lower()) if token}
    piece_name = None
    for candidate, canonical in (
        ("king", "king"),
        ("queen", "queen"),
        ("rook", "rook"),
        ("bishop", "bishop"),
        ("knight", "knight"),
        ("horse", "knight"),
        ("pawn", "pawn"),
    ):
        if candidate in tokens:
            piece_name = canonical
            break

    if piece_name is None:
        raise DatasetAdapterError(f"Unsupported piece label '{value}'.")

    if "white" in tokens or sanitized.startswith("w"):
        return f"white-{piece_name}"
    if "black" in tokens or sanitized.startswith("b"):
        return f"black-{piece_name}"

    raise DatasetAdapterError(
        f"Could not infer piece color from label '{value}'. Update canonicalize_piece_name()."
    )


def _normalize_xywh(x: float, y: float, w: float, h: float, width: int, height: int) -> NormalizedBox | tuple[float, float, float, float]:
    return (x / width, y / height, w / width, h / height)


def _normalize_xyxy(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> tuple[float, float, float, float]:
    box_width = max(x2 - x1, 1.0)
    box_height = max(y2 - y1, 1.0)
    x_center = x1 + box_width / 2.0
    y_center = y1 + box_height / 2.0
    return (
        x_center / width,
        y_center / height,
        box_width / width,
        box_height / height,
    )


def _clamp(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def _normalized_box(class_name: str, values: tuple[float, float, float, float]) -> NormalizedBox:
    x_center, y_center, width, height = values
    return NormalizedBox(
        class_name=class_name,
        x_center=_clamp(x_center),
        y_center=_clamp(y_center),
        width=_clamp(width),
        height=_clamp(height),
    )


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _collect_json_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.json") if path.is_file())


def _read_image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


@dataclass
class BaseAdapter(ABC):
    raw_root: Path

    @classmethod
    @abstractmethod
    def detect(cls, raw_root: Path) -> bool:
        raise NotImplementedError

    @abstractmethod
    def inspect(self) -> AdapterInspection:
        raise NotImplementedError

    @abstractmethod
    def load_samples(self) -> list[DetectionSample]:
        raise NotImplementedError


class YoloDirectoryAdapter(BaseAdapter):
    @classmethod
    def detect(cls, raw_root: Path) -> bool:
        return any(path.suffix == ".txt" for path in raw_root.rglob("*.txt")) and any(
            path.is_file() for path in _iter_image_files(raw_root)
        )

    def inspect(self) -> AdapterInspection:
        label_files = [path for path in self.raw_root.rglob("*.txt") if path.is_file()]
        image_files = list(_iter_image_files(self.raw_root))
        return AdapterInspection(
            adapter_name="yolo",
            notes=[
                f"Detected {len(image_files)} image files under {self.raw_root}.",
                f"Detected {len(label_files)} text label files under {self.raw_root}.",
                "Expected layout: YOLO labels with matching image stems.",
            ],
        )

    def _load_source_names(self) -> list[str]:
        yaml_files = sorted(self.raw_root.rglob("*.yaml")) + sorted(self.raw_root.rglob("*.yml"))
        for yaml_file in yaml_files:
            try:
                payload = load_yaml(yaml_file)
            except Exception:
                continue
            raw_names = payload.get("names")
            if raw_names is None:
                continue
            if isinstance(raw_names, dict):
                names = [name for _, name in sorted(raw_names.items(), key=lambda item: int(item[0]))]
            elif isinstance(raw_names, list):
                names = [str(name) for name in raw_names]
            else:
                continue
            return [canonicalize_piece_name(name) for name in names]
        return PIECE_CLASSES

    def _label_for_image(self, image_path: Path) -> Path | None:
        relative_path = image_path.relative_to(self.raw_root)
        candidates = {image_path.with_suffix(".txt")}

        parts = list(relative_path.parts)
        for index, part in enumerate(parts):
            if part.lower() == "images":
                label_relative = Path(*parts[:index], "labels", *parts[index + 1 :]).with_suffix(".txt")
                candidates.add(self.raw_root / label_relative)

        if relative_path.parent.name.lower() in SUPPORTED_SPLITS:
            candidates.add(image_path.parent.parent / "labels" / f"{image_path.stem}.txt")

        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def load_samples(self) -> list[DetectionSample]:
        source_names = self._load_source_names()
        if len(source_names) != len(PIECE_CLASSES):
            raise DatasetAdapterError(
                f"Expected 12 classes in the source YOLO dataset, found {len(source_names)}."
            )

        samples: list[DetectionSample] = []
        for image_path in sorted(_iter_image_files(self.raw_root)):
            label_path = self._label_for_image(image_path)
            if label_path is None:
                continue

            boxes: list[NormalizedBox] = []
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) != 5:
                    raise DatasetAdapterError(
                        f"Invalid YOLO label line in {label_path}:{line_number}. Expected 5 columns."
                    )
                class_index = int(float(parts[0]))
                try:
                    class_name = source_names[class_index]
                except IndexError as error:
                    raise DatasetAdapterError(
                        f"Class index {class_index} in {label_path} is outside the expected range."
                    ) from error
                boxes.append(
                    NormalizedBox(
                        class_name=class_name,
                        x_center=float(parts[1]),
                        y_center=float(parts[2]),
                        width=float(parts[3]),
                        height=float(parts[4]),
                    )
                )
            samples.append(
                DetectionSample(
                    source_name=self.raw_root.name,
                    image_path=image_path,
                    split=_infer_split(label_path) or _infer_split(image_path),
                    boxes=boxes,
                )
            )
        if not samples:
            raise DatasetAdapterError("No labeled YOLO samples were found.")
        return samples


class CocoJsonAdapter(BaseAdapter):
    @classmethod
    def detect(cls, raw_root: Path) -> bool:
        for json_file in _collect_json_files(raw_root):
            try:
                payload = _load_json(json_file)
            except Exception:
                continue
            if isinstance(payload, dict) and {"images", "annotations", "categories"} <= payload.keys():
                return True
        return False

    def _find_coco_json(self) -> Path:
        for json_file in _collect_json_files(self.raw_root):
            payload = _load_json(json_file)
            if isinstance(payload, dict) and {"images", "annotations", "categories"} <= payload.keys():
                return json_file
        raise DatasetAdapterError("No COCO annotation file was found.")

    def inspect(self) -> AdapterInspection:
        annotation_file = self._find_coco_json()
        payload = _load_json(annotation_file)
        return AdapterInspection(
            adapter_name="coco",
            notes=[
                f"Using COCO annotations from {annotation_file.relative_to(self.raw_root)}.",
                f"Images: {len(payload['images'])}, annotations: {len(payload['annotations'])}, categories: {len(payload['categories'])}.",
            ],
        )

    def load_samples(self) -> list[DetectionSample]:
        annotation_file = self._find_coco_json()
        payload = _load_json(annotation_file)

        category_map = {
            int(category["id"]): canonicalize_piece_name(str(category["name"]))
            for category in payload["categories"]
        }
        image_map = {int(image["id"]): image for image in payload["images"]}
        grouped_annotations: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for annotation in payload["annotations"]:
            grouped_annotations[int(annotation["image_id"])].append(annotation)

        samples: list[DetectionSample] = []
        for image_id, image_record in image_map.items():
            file_name = str(
                image_record.get("file_name")
                or image_record.get("path")
                or image_record.get("image_path")
                or ""
            )
            if not file_name:
                raise DatasetAdapterError("COCO image record missing file_name/path.")
            image_path = (self.raw_root / file_name).resolve()
            if not image_path.exists():
                image_path = (annotation_file.parent / file_name).resolve()
            if not image_path.exists():
                raise DatasetAdapterError(f"Could not find image file for COCO record '{file_name}'.")

            width = int(image_record.get("width") or 0)
            height = int(image_record.get("height") or 0)
            if width <= 0 or height <= 0:
                width, height = _read_image_size(image_path)

            boxes: list[NormalizedBox] = []
            for annotation in grouped_annotations.get(image_id, []):
                class_name = category_map[int(annotation["category_id"])]
                bbox = annotation.get("bbox")
                if not bbox or len(bbox) != 4:
                    raise DatasetAdapterError(f"Unsupported COCO bbox for image id {image_id}.")
                boxes.append(
                    _normalized_box(
                        class_name,
                        _normalize_xywh(float(bbox[0]) + float(bbox[2]) / 2.0, float(bbox[1]) + float(bbox[3]) / 2.0, float(bbox[2]), float(bbox[3]), width, height),
                    )
                )
            samples.append(
                DetectionSample(
                    source_name=self.raw_root.name,
                    image_path=image_path,
                    split=_infer_split(image_path),
                    boxes=boxes,
                )
            )
        if not samples:
            raise DatasetAdapterError("No COCO samples were found.")
        return samples


class PascalVocAdapter(BaseAdapter):
    @classmethod
    def detect(cls, raw_root: Path) -> bool:
        return any(path.suffix.lower() == ".xml" for path in raw_root.rglob("*.xml"))

    def inspect(self) -> AdapterInspection:
        xml_files = list(self.raw_root.rglob("*.xml"))
        return AdapterInspection(
            adapter_name="pascal_voc",
            notes=[
                f"Detected {len(xml_files)} Pascal VOC XML files.",
                "Expected fields: object/name and bndbox/xmin,ymin,xmax,ymax.",
            ],
        )

    def load_samples(self) -> list[DetectionSample]:
        samples: list[DetectionSample] = []
        for xml_file in sorted(self.raw_root.rglob("*.xml")):
            root = element_tree.parse(xml_file).getroot()
            file_name = root.findtext("filename")
            if not file_name:
                continue
            image_path = (xml_file.parent / file_name).resolve()
            if not image_path.exists():
                for suffix in IMAGE_SUFFIXES:
                    candidate = xml_file.with_suffix(suffix)
                    if candidate.exists():
                        image_path = candidate.resolve()
                        break
            if not image_path.exists():
                raise DatasetAdapterError(f"Could not find image for Pascal VOC file {xml_file}.")

            size_element = root.find("size")
            if size_element is not None:
                width = int(size_element.findtext("width", "0"))
                height = int(size_element.findtext("height", "0"))
            else:
                width, height = _read_image_size(image_path)

            boxes: list[NormalizedBox] = []
            for object_element in root.findall("object"):
                label = object_element.findtext("name")
                if not label:
                    continue
                class_name = canonicalize_piece_name(label)
                bbox_element = object_element.find("bndbox")
                if bbox_element is None:
                    raise DatasetAdapterError(f"Missing bndbox in {xml_file}.")
                normalized = _normalize_xyxy(
                    float(bbox_element.findtext("xmin", "0")),
                    float(bbox_element.findtext("ymin", "0")),
                    float(bbox_element.findtext("xmax", "0")),
                    float(bbox_element.findtext("ymax", "0")),
                    width,
                    height,
                )
                boxes.append(_normalized_box(class_name, normalized))
            samples.append(
                DetectionSample(
                    source_name=self.raw_root.name,
                    image_path=image_path,
                    split=_infer_split(xml_file) or _infer_split(image_path),
                    boxes=boxes,
                )
            )
        if not samples:
            raise DatasetAdapterError("No Pascal VOC samples were found.")
        return samples


class ChessRedAdapter(BaseAdapter):
    @classmethod
    def detect(cls, raw_root: Path) -> bool:
        return (raw_root / "annotations.json").exists() or "chessred" in raw_root.name.lower()

    def inspect(self) -> AdapterInspection:
        notes = [f"Inspecting ChessReD-style raw folder: {self.raw_root}."]
        annotations_path = self.raw_root / "annotations.json"
        if annotations_path.exists():
            payload = _load_json(annotations_path)
            if isinstance(payload, dict):
                notes.append(f"annotations.json top-level keys: {', '.join(sorted(payload.keys()))}.")
            elif isinstance(payload, list):
                notes.append(f"annotations.json contains a list with {len(payload)} records.")
        else:
            notes.append("annotations.json is missing.")
        if (self.raw_root / "chessred2k.zip").exists():
            notes.append("Found chessred2k.zip. Extract it under this folder before running conversion.")
        if (self.raw_root / "chessred.zip").exists():
            notes.append("Found chessred.zip. The full corpus alone is not enough for boxed detection labels.")
        return AdapterInspection(adapter_name="chessred", notes=notes)

    def _flatten_records(self, payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [record for record in payload if isinstance(record, dict)]
        if isinstance(payload, dict):
            if "records" in payload and isinstance(payload["records"], list):
                return [record for record in payload["records"] if isinstance(record, dict)]
            flat_records: list[dict[str, Any]] = []
            for split_name in SUPPORTED_SPLITS:
                split_value = payload.get(split_name)
                if isinstance(split_value, list):
                    for record in split_value:
                        if isinstance(record, dict):
                            flat_records.append({"split": split_name, **record})
            if flat_records:
                return flat_records
        raise DatasetAdapterError(
            "Could not flatten ChessReD annotations.json. Add a dedicated adapter once the extracted structure is confirmed."
        )

    def _record_image_path(self, record: dict[str, Any]) -> Path:
        for key in ("image_path", "file_name", "filename", "image", "path"):
            value = record.get(key)
            if not value:
                continue
            candidate = (self.raw_root / str(value)).resolve()
            if candidate.exists():
                return candidate
            candidate = (self.raw_root / "images" / str(value)).resolve()
            if candidate.exists():
                return candidate
        raise DatasetAdapterError(
            "Could not resolve an image path from ChessReD annotations. Update _record_image_path() for the actual schema."
        )

    def _extract_boxes(self, record: dict[str, Any], image_width: int, image_height: int) -> list[NormalizedBox]:
        box_lists: list[Any] = []
        for key in ("boxes", "bounding_boxes", "bboxes", "annotations", "pieces"):
            if key in record and isinstance(record[key], list):
                box_lists.append(record[key])

        if not box_lists:
            raise DatasetAdapterError(
                "No bounding boxes were found in the ChessReD annotations record. "
                "This usually means you only have the full ChessReD corpus and not the boxed ChessReD2K subset."
            )

        boxes: list[NormalizedBox] = []
        for items in box_lists:
            for item in items:
                if not isinstance(item, dict):
                    continue

                label_value = item.get("class") or item.get("label") or item.get("name") or item.get("piece")
                if label_value is None:
                    continue
                class_name = canonicalize_piece_name(str(label_value))

                if "bbox" in item and isinstance(item["bbox"], list) and len(item["bbox"]) == 4:
                    bbox = [float(value) for value in item["bbox"]]
                    if max(bbox) <= 1.0:
                        boxes.append(_normalized_box(class_name, tuple(bbox)))
                        continue
                    normalized = _normalize_xywh(
                        bbox[0] + bbox[2] / 2.0,
                        bbox[1] + bbox[3] / 2.0,
                        bbox[2],
                        bbox[3],
                        image_width,
                        image_height,
                    )
                    boxes.append(_normalized_box(class_name, normalized))
                    continue

                if {"x", "y", "width", "height"} <= item.keys():
                    normalized = _normalize_xywh(
                        float(item["x"]) + float(item["width"]) / 2.0,
                        float(item["y"]) + float(item["height"]) / 2.0,
                        float(item["width"]),
                        float(item["height"]),
                        image_width,
                        image_height,
                    )
                    boxes.append(_normalized_box(class_name, normalized))
                    continue

                if {"xmin", "ymin", "xmax", "ymax"} <= item.keys():
                    normalized = _normalize_xyxy(
                        float(item["xmin"]),
                        float(item["ymin"]),
                        float(item["xmax"]),
                        float(item["ymax"]),
                        image_width,
                        image_height,
                    )
                    boxes.append(_normalized_box(class_name, normalized))
                    continue

        if not boxes:
            raise DatasetAdapterError(
                "Boxes were present but no supported bounding-box schema matched. "
                "Update ChessRedAdapter._extract_boxes() after confirming the annotation structure."
            )
        return boxes

    def load_samples(self) -> list[DetectionSample]:
        annotations_path = self.raw_root / "annotations.json"
        if not annotations_path.exists():
            raise DatasetAdapterError(
                f"Expected ChessReD annotations at {annotations_path}, but the file is missing."
            )
        records = self._flatten_records(_load_json(annotations_path))

        samples: list[DetectionSample] = []
        for record in records:
            image_path = self._record_image_path(record)
            width, height = _read_image_size(image_path)
            boxes = self._extract_boxes(record, width, height)
            samples.append(
                DetectionSample(
                    source_name=self.raw_root.name,
                    image_path=image_path,
                    split=str(record.get("split")) if record.get("split") else _infer_split(image_path),
                    boxes=boxes,
                )
            )
        if not samples:
            raise DatasetAdapterError("No ChessReD samples were created from annotations.json.")
        return samples


ADAPTERS: tuple[type[BaseAdapter], ...] = (
    YoloDirectoryAdapter,
    CocoJsonAdapter,
    PascalVocAdapter,
    ChessRedAdapter,
)


def load_dataset_from_root(raw_root: Path) -> tuple[list[DetectionSample], AdapterInspection]:
    raw_root = raw_root.resolve()
    if not raw_root.exists():
        raise DatasetAdapterError(f"Raw dataset directory does not exist: {raw_root}")
    if not any(raw_root.iterdir()):
        raise DatasetAdapterError(f"Raw dataset directory is empty: {raw_root}")

    errors: list[str] = []
    for adapter_cls in ADAPTERS:
        if not adapter_cls.detect(raw_root):
            continue
        adapter = adapter_cls(raw_root)
        inspection = adapter.inspect()
        try:
            return adapter.load_samples(), inspection
        except DatasetAdapterError as error:
            errors.append(f"{adapter_cls.__name__}: {error}")

    error_text = "\n".join(errors) if errors else "No supported adapter matched the raw dataset."
    raise DatasetAdapterError(error_text)

