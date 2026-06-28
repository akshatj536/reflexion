import json
import os
from pathlib import Path

MEMORY_FILE = Path(__file__).parent / "memory.json"


def _load() -> dict:
    if not MEMORY_FILE.exists():
        return {}
    with open(MEMORY_FILE) as f:
        return json.load(f)


def _save(data: dict) -> None:
    with open(MEMORY_FILE, "w") as f:
        json.dump(data, f, indent=2)


def save_reflection(task_id: str, attempt_n: int, critique: str) -> None:
    data = _load()
    if task_id not in data:
        data[task_id] = []
    data[task_id].append({"attempt": attempt_n, "critique": critique})
    _save(data)


def get_reflections(task_id: str) -> list[str]:
    """Return ordered list of past critique strings for this task."""
    data = _load()
    entries = data.get(task_id, [])
    return [e["critique"] for e in entries]


def clear_reflections(task_id: str) -> None:
    data = _load()
    data.pop(task_id, None)
    _save(data)
