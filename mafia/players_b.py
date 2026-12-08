from __future__ import annotations

from collections import Counter

from .players import Bot


# --- 1. retaliation -----------------------------------------------------------

class TitForTatBot(Bot):

    def vote(self, view):
        last_round = view.public.round - 1
        counts = Counter(
            v.voter for v in view.public.votes
            if v.round == last_round and v.target == view.id
            and v.voter in view.public.alive and v.voter != view.id
        )
        if not counts:
            candidates = [p for p in view.public.alive if p != view.id]
            return self.protectPartner(view, self.rng.choice(candidates))

        top = max(counts.values())
        leaders = [p for p, c in counts.items() if c == top]
        return self.protectPartner(view, self.rng.choice(leaders))

    def accuse(self, view):
        return self.vote(view)


# --- 2. going against the crowd -----------------------------------------------

class ContrarianBot(Bot):

    def vote(self, view):
        last_round = view.public.round - 1
        candidates = [p for p in view.public.alive if p != view.id]
        counts = Counter({p: 0 for p in candidates})
        for v in view.public.votes:
            if v.round == last_round and v.target in counts:
                counts[v.target] += 1

        fewest = min(counts.values())
        leaders = [p for p, c in counts.items() if c == fewest]
        return self.protectPartner(view, self.rng.choice(leaders))


# --- 3. reactive silence ------------------------------------------------------

class SilentUntilAccusedBot(Bot):

    def _accusers(self, view):
        return Counter(
            a.accuser for a in view.public.accusations
            if a.target == view.id and a.accuser in view.public.alive
            and a.accuser != view.id
        )

    def vote(self, view):
        counts = self._accusers(view)
        if not counts:
            candidates = [p for p in view.public.alive if p != view.id]
            return self.protectPartner(view, self.rng.choice(candidates))
        top = max(counts.values())
        leaders = [p for p, c in counts.items() if c == top]
        return self.protectPartner(view, self.rng.choice(leaders))

    def accuse(self, view):
        if not self._accusers(view):
            return None                      # nobody has come for me yet
        return self.vote(view)


# --- 4. noise -----------------------------------------------------------------

class ErraticBot(Bot):
    """Mostly follows the most-accused rule, but ignores it 30% of the time.

    Tests robustness to plain unpredictability rather than to a different
    strategy. A well-built Bayesian agent should lose accuracy here but stay
    calibrated, because noise should make it LESS certain, not confidently wrong.
    """

    IRRATIONALITY = 0.30

    def vote(self, view):
        candidates = [p for p in view.public.alive if p != view.id]

        if self.rng.random() < self.IRRATIONALITY:
            return self.protectPartner(view, self.rng.choice(candidates))

        counts = Counter(
            a.target for a in view.public.accusations
            if a.target in view.public.alive and a.target != view.id
        )
        if not counts:
            return self.protectPartner(view, self.rng.choice(candidates))
        top = max(counts.values())
        leaders = [p for p, c in counts.items() if c == top]
        return self.protectPartner(view, self.rng.choice(leaders))

    def accuse(self, view):
        if self.rng.random() < 0.5:
            return self.vote(view)
        return None


# --- 5. The adversarial one ---------------------------------------------------

class CoverBuilderBot(Bot):

    def protectPartner(self, view, target):
        """Round 1: no protection at all. Afterwards: the normal rule."""
        if view.public.round <= 1:
            return target
        return super().protectPartner(view, target)

    def vote(self, view):
        if view.is_impostor and view.partner in view.public.alive \
                and view.public.round <= 1:
            return view.partner              # deliberate cover-building

        candidates = [p for p in view.public.alive if p != view.id]
        return self.protectPartner(view, self.rng.choice(candidates))

    def accuse(self, view):
        return None


# --- The factory --------------------------------------------------------------

PERSONALITIES_B = [
    TitForTatBot,
    ContrarianBot,
    SilentUntilAccusedBot,
    ErraticBot,
    CoverBuilderBot,
]


def bot_factory_b(player_id, is_impostor, partner, rng):
    """Same contract as players.bot_factory, drawing from Population B."""
    return rng.choice(PERSONALITIES_B)(rng)


def bot_factory_mixed(player_id, is_impostor, partner, rng):
    
    from .players import PERSONALITIES
    pool = list(PERSONALITIES) + PERSONALITIES_B
    return rng.choice(pool)(rng)