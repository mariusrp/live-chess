# Live Chess Phase 1: YOLO26 Piece Detection

This repository is set up for Phase 1 only: detecting the 12 chess piece classes in still images with Ultralytics YOLO26.

It is intentionally scoped for a clean local workflow in VSCode:

- raw datasets live under `data/raw/`
- dataset preparation converts them into a single YOLO detection dataset under `data/yolo_piece/`
- training, validation, and prediction use small Python entry points in `scripts/`
- the code is modular so you can extend it later with board detection, square mapping, tracking, and full position reconstruction

## Project Layout

```text
live-chess/
├── .vscode/
├── configs/
│   └── train/
├── data/
│   ├── interim/
│   ├── raw/
│   │   ├── chessred/
│   │   └── custom_images/
│   └── yolo_piece/
│       ├── images/
│       ├── labels/
│       └── dataset.yaml
├── docs/
├── models/
├── notebooks/
├── outputs/
├── runs/
├── scripts/
├── src/
│   └── live_chess/
└── tests/
```

## Recommended Dataset Strategy

Use ChessReD as the main raw source folder:

- place the downloaded dataset files under `data/raw/chessred/`
- for Phase 1 piece detection, prefer the box-annotated `ChessReD2K` subset inside that folder
- keep `data/raw/custom_images/` reserved for your own later captures and annotations

Important note:

- the full ChessReD corpus is large and useful, but the official dataset notes say only the `ChessReD2K` subset includes manual piece bounding boxes
- if you place only the full `chessred.zip` contents without box annotations, the prep script will inspect the structure, explain what is missing, and stop with clear next steps instead of silently producing a bad YOLO dataset

## VSCode Setup

Run these commands from the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Then in VSCode:

1. Open the repository folder.
2. Press `Cmd+Shift+P`.
3. Run `Python: Select Interpreter`.
4. Choose `.venv/bin/python`.

The workspace already includes `.vscode/settings.json` that points VSCode at the local `.venv`.
Ultralytics settings are also redirected into a repo-local `.ultralytics/` folder so the training scripts stay self-contained.

## Where To Place Raw Data

Main dataset:

```text
data/raw/chessred/
```

Examples of acceptable contents:

```text
data/raw/chessred/
├── annotations.json
├── chessred2k.zip
├── chessred.zip
└── extracted/
```

Later custom data:

```text
data/raw/custom_images/
```

For custom images, the prep pipeline is ready to merge data from supported YOLO, COCO, or Pascal VOC style layouts.

## Dataset Preparation

First run, after placing the raw dataset:

```bash
source .venv/bin/activate
python scripts/prepare_chessred.py --raw-root data/raw/chessred
```

If you later want to merge your own annotated images too:

```bash
source .venv/bin/activate
python scripts/prepare_chessred.py \
  --raw-root data/raw/chessred \
  --custom-root data/raw/custom_images \
  --include-custom
```

Useful options:

- `--copy-mode symlink` keeps the YOLO dataset lightweight by linking files instead of copying them
- `--copy-mode copy` makes a fully materialized dataset under `data/yolo_piece/`
- `--dry-run` inspects and reports without writing files

The prep script will:

- inspect the raw dataset structure
- select the best adapter it can find
- normalize labels into the 12 target classes
- build `train`, `val`, and `test` image and label folders
- generate `data/yolo_piece/dataset.yaml`
- print summary counts by split and class

## Train YOLO26

Start with the default config:

```bash
source .venv/bin/activate
python scripts/train_yolo26_piece.py --config configs/train/yolo26_piece.yaml
```

Common overrides:

```bash
source .venv/bin/activate
python scripts/train_yolo26_piece.py \
  --config configs/train/yolo26_piece.yaml \
  --model yolo26s.pt \
  --epochs 150 \
  --imgsz 960
```

## Validate

```bash
source .venv/bin/activate
python scripts/validate_yolo26_piece.py \
  --weights runs/train/yolo26-piece/weights/best.pt
```

Validate against the test split instead of validation:

```bash
source .venv/bin/activate
python scripts/validate_yolo26_piece.py \
  --weights runs/train/yolo26-piece/weights/best.pt \
  --split test
```

## Predict On Images

Predict against the generated test images:

```bash
source .venv/bin/activate
python scripts/predict_yolo26_piece.py \
  --weights runs/train/yolo26-piece/weights/best.pt \
  --source data/yolo_piece/images/test
```

Or predict on any folder of unseen photos:

```bash
source .venv/bin/activate
python scripts/predict_yolo26_piece.py \
  --weights runs/train/yolo26-piece/weights/best.pt \
  --source outputs/manual_eval_inputs
```

## Adding Your Own Images Later

Keep your own captures under `data/raw/custom_images/`.

Recommended future layout:

```text
data/raw/custom_images/
├── images/
├── labels/
└── dataset.yaml
```

If your custom annotations use:

- YOLO format: the prep pipeline can usually merge them directly
- COCO JSON: the prep pipeline can usually merge them directly
- Pascal VOC XML: the prep pipeline can usually merge them directly

If your format is different, add another adapter under `src/live_chess/datasets/adapters.py` and rerun prep.

## Phase Boundary

This repo does not implement:

- full board state reconstruction
- FEN generation
- move tracking
- live video tracking

Those belong to later phases. Phase 1 is piece detection only.

## Next Step After Phase 1

After you have a reliable piece detector, the next clean extension is:

1. board detection
2. chessboard corner localization or homography estimation
3. square mapping
4. piece-to-square assignment
5. only then FEN generation and temporal tracking
