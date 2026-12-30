"""Small, strict JSON helpers shared by the offline stages."""

import json
from pathlib import Path


def records(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"Invalid JSON in {path} at line {i}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Expected a JSON object in {path} at line {i}")
                yield row


def index(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        if not key or key in result:
            raise ValueError(f"Missing or duplicate {field}: {key}")
        result[key] = row
    return result


def save(path, value, *, lines=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for row in value if lines else [value]:
            print(
                json.dumps(row, ensure_ascii=False, allow_nan=False, indent=None if lines else 2),
                file=f,
            )
