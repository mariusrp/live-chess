from __future__ import annotations

import os
from pathlib import Path

from live_chess.constants import PROJECT_ROOT


def configure_ultralytics_environment() -> Path:
    config_dir = PROJECT_ROOT / ".ultralytics"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
    return config_dir

