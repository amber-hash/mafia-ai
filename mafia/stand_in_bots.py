"""
A minimal bot with no personality and no partner protection.

Originally a placeholder so the engine could run before the real bots existed.
It is KEPT ON PURPOSE: tests/test_engine.py uses it to test the engine in
isolation. Those tests are about turn order, win conditions and the invariants,
and they should not depend on how any particular personality behaves - if a
Population A bot changed, an engine test failing because of it would be
misleading.

Not used by demo.py or by any experiment; those all use players.bot_factory.
"""

from __future__ import annotations

import random
from typing import Optional

from .state import PlayerView


class StandInRandomBot:
    def __init__(self, player_id: int, is_impostor: bool,
                 partner: Optional[int], rng: random.Random):
        self.id = player_id
        self.rng = rng

    def _others(self, view: PlayerView) -> list[int]:
        return [p for p in view.public.alive if p != self.id]

    def accuse(self, view: PlayerView) -> Optional[int]:
        # Accuse someone half the time, stay silent otherwise.
        return self.rng.choice(self._others(view)) if self.rng.random() < 0.5 else None

    def vote(self, view: PlayerView) -> int:
        return self.rng.choice(self._others(view))


def stand_in_factory(player_id, is_impostor, partner, rng):
    return StandInRandomBot(player_id, is_impostor, partner, rng)