from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_config() -> dict[str, Any]:
    """Load the editable project configuration, with paths rooted at the project."""
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    config["storage"]["database_path"] = str(ROOT / config["storage"]["database_path"])
    config["storage"]["output_directory"] = str(ROOT / config["storage"]["output_directory"])
    model = Path(config["detector"]["model_path"])
    config["detector"]["model_path"] = str(model if model.is_absolute() else ROOT / model)
    return config
