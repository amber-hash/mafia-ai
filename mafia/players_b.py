"""
Population B - the held-out bots (Student B owns this file).

WRITTEN AFTER THE LIKELIHOOD WAS FROZEN. That ordering is the whole point and
it is visible in the git history: Student A's model was committed first, these
bots second, and nothing in `likelihood.py` was changed afterwards.

Why that matters. Every number in the results table so far comes from games
played by Population A - the same five personalities the likelihood models.
The agents were, in effect, handed the exact generative process they are trying
to invert. An instructor's first question at the demo will be "aren't you just
testing against bots you designed?", and without this file the honest answer is
yes.

These five are deliberately NOT in the likelihood's list of personalities, so
every agent is now wrong about how the players behave. The question the mismatch
experiment answers is: how gracefully does each agent degrade?

  TitForTatBot          retaliates against whoever voted for it last round
  ContrarianBot         votes for whoever is attracting the FEWEST votes
  SilentUntilAccusedBot stays quiet until accused, then hits back
  ErraticBot            ignores its own rule 30% of the time
  CoverBuilderBot       an impostor that votes for its own PARTNER in round 1

CoverBuilderBot is the sharp one. Every agent's central assumption is that
impostors avoid their partners; this bot does the opposite on purpose, early,
to buy credibility. Expect the agents to push probability AWAY from the true
impostors at first, and watch whether they recover.
"""

from __future__ import annotations

from collections import Counter

from .players import Bot


# --- 1. retaliation -----------------------------------------------------------

class TitForTatBot(Bot):
    """Votes for whoever voted for ME last round.

    Different from GrudgeHolderBot, which reacts to ACCUSATIONS and counts them
    over the whole game. This reacts to votes, and only the most recent round,
    so its behaviour swings sharply from round to round.
    """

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
    """Votes for whoever got the FEWEST votes last round.

    The exact inverse of BandwagonerBot. Any likelihood that has learned "votes
    cluster on the popular target" is actively misled by this one, rather than
    merely uninformed about it.
    """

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
    """Says nothing until somebody accuses it, then accuses back.

    Its accusation behaviour CHANGES partway through the game. The likelihood
    assumes each seat has one fixed personality for the whole game, so this bot
    breaks that assumption directly - it looks like a QuietBot that turns into a
    GrudgeHolderBot.
    """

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
    """An impostor that votes for its own partner in round 1, on purpose.

    This is the bot the whole experiment is built around. Every agent in the
    project rests on one assumption: an impostor avoids voting for their
    partner, roughly 85% of the time. A vote at the partner is therefore strong
    evidence AGAINST that pair being the impostors.

    CoverBuilderBot inverts exactly that. In round 1 it votes straight at its
    partner, buying credibility at the cost of one vote, and plays normally
    afterwards. Note it overrides protectPartner rather than working around it,
    so the deviation is explicit rather than hidden.

    Predicted effect: in round 1 every agent pushes probability AWAY from the
    true pair. The interesting question - and the one worth a figure - is
    whether they recover as later rounds accumulate, and how confident they were
    while they were wrong.
    """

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
    """Half Population A, half Population B - a partial-mismatch condition.

    Gives a middle point on the degradation curve, rather than only the two
    extremes of "exactly the modelled bots" and "none of them".
    """
    from .players import PERSONALITIES
    pool = list(PERSONALITIES) + PERSONALITIES_B
    return rng.choice(pool)(rng)