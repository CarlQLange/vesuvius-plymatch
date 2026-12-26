"""Whether two pieces of papyrus, one on each side of a break, are the same sheet."""

from dataclasses import dataclass

import numpy as np
from fiberjoin.segment import Segment

from .match import match

JOIN_AT = 0.8  # fiberjoin's bar, kept before the test on Scroll 1


@dataclass(frozen=True)
class Piece:
    """A sheet that stops at a break: its last pixel, the place along the break, and where the missing part lies.

    `also` names other candidates that trace this same piece.
    """

    sheet: Segment
    side: str
    edge: int
    centre: int
    also: tuple = ()

    @property
    def names(self):
        return {self.sheet.name, *self.also}

    def matched(self, candidates, gap_mm, scan):
        return match(self.sheet, candidates, self.side, self.edge, self.centre, gap_mm, scan)["candidates"]


def join(one, other, candidates, gap_mm, scan):
    """Match from both sides of a break and join the pieces only if each leads to the other."""
    return agreed(one.matched(candidates, gap_mm, scan), other.names, other.matched(candidates, gap_mm, scan), one.names)


def agreed(there, names_there, back, names_back, bar=JOIN_AT):
    """The chance that two pieces join, from the ranked candidates of each side and the names of the piece it should reach."""
    ways = [(there, names_there), (back, names_back)]
    each_leads = all(max(ranked, key=lambda c: c[1])[0] in names for ranked, names in ways)
    odds = np.mean([log_odds(sum(c[1] for c in ranked if c[0] in names)) for ranked, names in ways])
    chance = float(1 / (1 + np.exp(-odds)))
    return {"join": bool(each_leads and chance >= bar), "chance": chance}


def log_odds(chance, least=1e-9):
    return np.log((chance + least) / (1 - chance + least))
