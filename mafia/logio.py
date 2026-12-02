"""
Saving and loading games (Student B owns this file).

One game per line, as JSON. That format - "JSON Lines", .jsonl - is chosen on
purpose: a file of 100,000 games can be streamed one line at a time instead of
loaded into memory all at once, and appending another game never requires
rewriting the file.

The actual JSON conversion is already done for us: Liv's GameRecord has
to_dict() and from_dict(), and from_dict() checks the schema version and
raises if it does not match. So all this file does is the file handling.
"""

from __future__ import annotations

import json
import os
from typing import Iterable, Iterator

from .state import GameRecord


def save_games(records: Iterable[GameRecord], path: str) -> int:
    """Write games to `path`, one JSON object per line. Returns how many.

    Takes any iterable, so a generator of games can be streamed straight to
    disk without ever holding them all in memory.
    """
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
    """Yield games from `path` one at a time.

    This is a generator, not a list - it reads lazily, so the whole file is
    never in memory. Wrap it in list() if you genuinely need them all at once.

    A blank line is skipped. A corrupt line raises, naming the line number,
    because silently dropping a game would quietly bias every experiment.
    """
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