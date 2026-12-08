"""Portable locations for local datasets, checkpoints, priors, and generated files.

Set the PEER_VAD_* environment variables before starting an entry point. Input
defaults are examples; generated files default to the local outputs directory.
"""

import os
import sys
from pathlib import Path


def _location(name, default):
    return str(Path(os.environ.get(name, default)).expanduser().resolve())


DATA_ROOT = _location("PEER_VAD_DATA_ROOT", "/path/to/your/datasets")
WORK_ROOT = _location("PEER_VAD_WORK_ROOT", "./outputs")
MODEL_ROOT = _location("PEER_VAD_MODEL_ROOT", "/path/to/your/models")
BASELINE_ROOT = _location("PEER_VAD_BASELINE_ROOT", "/path/to/your/baseline_predictions")
DINO_ROOT = _location("PEER_VAD_DINO_ROOT", "/path/to/your/GroundingDINO")
DINO_PYTHON = _location("PEER_VAD_DINO_PYTHON", sys.executable)
QWEN_MODEL = _location("PEER_VAD_QWEN_MODEL", str(Path(MODEL_ROOT) / "Qwen2-VL-7B"))
YOLO_WEIGHTS = _location("PEER_VAD_YOLO_WEIGHTS", str(Path(MODEL_ROOT) / "yolov10l.pt"))
YOLO_V8_WEIGHTS = _location("PEER_VAD_YOLO_V8_WEIGHTS", str(Path(MODEL_ROOT) / "yolov8n.pt"))
