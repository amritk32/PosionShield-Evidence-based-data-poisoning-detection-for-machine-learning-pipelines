"""JSON file helpers."""

import json
from pathlib import Path
from typing import Any


def save_json(path: str | Path, data: Any) -> None:
    """Save data as indented UTF-8 JSON, creating parent directories."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> Any:
    """Load JSON data from a UTF-8 file."""
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)
