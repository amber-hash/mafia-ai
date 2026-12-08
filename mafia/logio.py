from __future__ import annotations

import json
import os
from typing import Iterable, Iterator

from .state import GameRecord


def save_games(records: Iterable[GameRecord], path: str) -> int:
    
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict()) + "\n")
            n += 1
    return n


def load_games(path: str) -> Iterator[GameRecord]:
    
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield GameRecord.from_dict(json.loads(line))
            except Exception as e:
                raise ValueError(f"{path} line {lineno}: {e}") from e


def count_games(path: str) -> int:
    """How many games are in the file, without parsing any of them."""
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())