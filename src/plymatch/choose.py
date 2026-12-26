"""Choose the places of the Scroll 1 test again, at random, and check them against the ones in scroll1.json.

A place is tried at a random spot of one set of traces, the broken sheets, among the nearest turns of a second set, the
candidates. The right answers are the candidates that lie where the broken sheet's own trace carries on.
"""

import argparse
from collections import namedtuple
from functools import cache, partial
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter
from scipy.spatial import cKDTree

from .drawn import Blocks, Drawn
from .joins import SCROLL, VOXEL_UM, places, trace

TORN = ("20260623150417-w064-068", "20260623151041-w069-072", "20260623161233-w101-103", "20260623161921-w104-106")
CANDIDATES = (
    "20260701183129-w059-063", "20260701183130-w064-068", "20260701183131-w069-072", "20260701183132-w073-076",
    "20260701183139-w098-100", "20260701183140-w101-103", "20260701183141-w104-106", "20260701183142-w107-109",
)  # fmt: skip

VOLUME = "2.4um-0.22m-78keV-volume-20260411134726.zarr"
UNPUBLISHED = TORN[-1]  # it has no surface volume, so where it's empty was found by drawing it from the scan, and is kept here

NODE_MM = 20 * VOXEL_UM / 1000
COARSE_MM = 32 * VOXEL_UM / 1000  # a pixel of the map that broken places are looked for on
COARSE = 0.625  # of its pixels to a node
TRIED = 400

Kind = namedtuple("Kind", "name seed wanted gap_mm broken")
KINDS = (
    Kind("tear", 11, 45, 3.0, lambda share: share >= 0.4),
    Kind("hidden", 12, 25, 2.0, lambda share: share < 0.1),
)
SAME_UM = 47  # traces this close are the same sheet, as fiberjoin has it
TURNS = 4  # candidates on each side of the nearest
Turn = namedtuple("Turn", "away_um trace row col")


def main():
    parser = argparse.ArgumentParser(prog="python -m plymatch.choose", description=__doc__.split("\n")[0])
    parser.add_argument("traces", type=Path, help="folder for the traces, which take about 5 GB")
    args = parser.parse_args()
    for kind in KINDS:
        chosen, listed = list(chosen_places(args.traces, kind)), [p for p in places() if p["kind"] == kind.name]
        same = sum(a == b for a, b in zip(chosen, listed))
        print(f"{kind.name}: {same} of {len(listed)} listed places chosen again")


def chosen_places(folder, kind):
    torn, others = (Turns([(name, trace(folder, name)) for name in names]) for names in (TORN, CANDIDATES))
    spots = scattered(folder, kind, np.random.default_rng(kind.seed))
    tried = (described(torn, others, kind, i, spot) for i, spot in enumerate(spots))
    return islice(filter(None, tried), kind.wanted)


def scattered(folder, kind, random):
    """Spots with the wanted share of broken fibres, in random order and 15 mm or more apart on a sheet."""
    found = [(name, side, *at) for name in TORN for side in ("below", "right") for at in broken_places(folder, name, side, kind, random)]
    kept = []
    for i in random.permutation(len(found)):
        name, side, u, v = found[i]
        row, col = (u, v) if side == "below" else (v, u)
        apart = lambda other: other[0] != name or max(abs(other[2] - row), abs(other[3] - col)) * COARSE_MM > 15
        if all(map(apart, kept)):
            kept.append((name, side, row, col))
        if len(kept) == TRIED:
            break
    return [(name, side, int(row / COARSE), int(col / COARSE)) for name, side, row, col in kept]


def broken_places(folder, name, side, kind, random):
    """Where the share of lines across the gap that meet 0.4 mm of empty space, over 12 mm, is as wanted.

    There must be papyrus on 90% of 3 mm to either side, over 24 mm.
    """
    papyrus, empty, valid = airy(folder, name)
    if side == "right":
        papyrus, empty, valid = papyrus.T, empty.T, valid.T
    gap, run, wide, wider, tall = (round(mm / COARSE_MM) for mm in (kind.gap_mm, 0.4, 12, 24, 3))
    centres = minimum_filter1d(empty.astype(np.uint8), run, axis=0, mode="constant")
    crossed = maximum_filter1d(centres, max(1, gap - run + 1), axis=0, mode="constant").astype(np.float32)
    share = uniform_filter(crossed, (1, wide), mode="constant")
    held = uniform_filter((valid & papyrus).astype(np.float32), (tall, wider), mode="constant") > 0.9
    off = gap // 2 + tall // 2 + 1
    both = np.zeros(empty.shape, bool)
    both[off:-off] = held[: -2 * off] & held[2 * off :]
    at = np.argwhere(both & kind.broken(share))
    return at[random.permutation(len(at))[:4000]].tolist() if len(at) else []


@cache
def airy(folder, name):
    """On a coarse grid, where there's papyrus, where there's hardly any, and where the sheet was traced."""
    nodes = trace(folder, name)
    layers = Blocks(f"{SCROLL}/segments/{name}/surface-volumes/{VOLUME}/5", 1, None) if name != UNPUBLISHED else None
    if layers:
        count, *canvas = layers.shape
        bright = layers.box(np.array([count // 2 - 10, 0, 0]), np.array([count // 2 + 10, *canvas])).mean(0, dtype=np.float32)
        papyrus = bright > 0
    else:
        kept = np.load(Path(__file__).parent / "w104-106.npz")
        canvas = tuple(kept["shape"])
        papyrus, empty = (np.unpackbits(kept[k], count=np.prod(canvas)).reshape(canvas) > 0 for k in ("papyrus", "empty"))
    row, col = (np.minimum((np.arange(n) / COARSE).astype(int), last - 1) for n, last in zip(papyrus.shape, nodes.shape))
    valid = (nodes[row][:, col] > 0).all(-1)
    if layers:
        empty = valid & (bright < 0.6 * np.median(bright[valid & papyrus]))
    return papyrus, empty, valid


class Turns:
    """Finds the turns of some traces that pass near a point."""

    def __init__(self, traces):
        self.traces = traces
        thinned = [np.asarray(nodes[::8, ::8]) for _, nodes in traces]
        at = [np.argwhere((nodes > 0).all(-1)) for nodes in thinned]
        self.points = np.concatenate([nodes[tuple(i.T)] for nodes, i in zip(thinned, at)])
        self.at = np.concatenate([np.c_[np.full(len(i), k), 8 * i] for k, i in enumerate(at)])
        self.tree = cKDTree(self.points)

    def near(self, point, within_mm=2.6, apart=150):
        """Outwards. Nodes of one trace that are more than `apart` columns from the next belong to different turns."""
        close = np.array(self.tree.query_ball_point(point, within_mm * 1000 / VOXEL_UM), int)
        found = []
        for k in np.unique(self.at[close, 0]):
            of = close[self.at[close, 0] == k]
            of = of[np.argsort(self.at[of, 2])]
            for turn in np.split(of, np.flatnonzero(np.diff(self.at[of, 2]) > apart) + 1):
                nearest = turn[np.linalg.norm(self.points[turn] - point, axis=1).argmin()]
                found.append(self.refined(int(k), *self.at[nearest, 1:], point))
        return sorted(found, key=lambda turn: (turn.trace, turn.col))

    def refined(self, k, row, col, point, reach=10):
        top, left = max(row - reach, 0), max(col - reach, 0)
        part = np.asarray(self.traces[k][1][top : row + reach + 1, left : col + reach + 1])
        away = np.where((part > 0).all(-1), np.linalg.norm(part - point, axis=-1), 1e9)
        i, j = np.unravel_index(away.argmin(), away.shape)
        return Turn(float(away.min()) * VOXEL_UM, k, int(top + i), int(left + j))

    def patch(self, turn, tall, wide):
        """The trace and corners of a piece around a turn, and the piece as a sheet with no papyrus drawn."""
        name, nodes = self.traces[turn.trace]
        top, bottom = max(0, turn.row - tall), min(nodes.shape[0], turn.row + tall)
        left, right = max(0, turn.col - wide), min(nodes.shape[1], turn.col + wide)
        return [name, top, bottom, left, right], Drawn(name, nodes[top:bottom, left:right], None, VOXEL_UM)


def described(torn, others, kind, i, spot):
    """A place as scroll1.json lists it, or None if it can't be used."""
    name, side, row, col = spot
    point = np.asarray(dict(torn.traces)[name][row, col]).astype(float)
    if not (point > 0).all():
        return None
    along, across = int(28 / NODE_MM), int((8 + kind.gap_mm / 2) / NODE_MM)
    size = (across, along) if side == "below" else (along, across)
    own, near = torn.near(point), others.near(point)
    if min(turn.away_um for turn in near) > 400:
        return None
    here, there = (min(range(len(turns)), key=lambda k: turns[k].away_um) for turns in (own, near))
    patches = {f"{t.trace}:{t.col}": others.patch(t, *size) for t in near[max(0, there - TURNS) : there + TURNS + 1]}
    patches = {name: patch for name, patch in patches.items() if patch[1].valid.mean() > 0.3}
    if len(patches) < 4:
        return None
    sheets = {name: sheet for name, (_, sheet) in patches.items()}

    corners, sheet = torn.patch(own[here], *size)
    at = [(own[here].row - corners[1] + 0.5) * 2.5, (own[here].col - corners[3] + 0.5) * 2.5]
    away, centre = at if side == "below" else at[::-1]
    pixels = lambda mm: mm / sheet.px_mm
    before = away - pixels(kind.gap_mm) / 2
    beyond = before + pixels(kind.gap_mm)
    along_gap = np.arange(centre - pixels(6), centre + pixels(6), 8)
    beside_gap = before - pixels(2), before - pixels(0.2), beyond + pixels(0.2), beyond + pixels(2)
    lines = [line(sheet, side, u, along_gap) for u in beside_gap]
    if min(map(len, lines)) < 10:
        return None
    apart = lambda other: [float(np.median(other.distance(points))) * VOXEL_UM for points in lines]
    distances = {name: apart(other) for name, other in sheets.items()}
    if not any(max(d) <= SAME_UM for d in distances.values()):
        return None  # the two sets of traces disagree here

    back = {"below": "above", "right": "left"}[side]
    piece = lambda of, side, edge, centre: {"sheet": of, "side": side, "edge": int(edge), "centre": int(centre)}
    pieces = {"torn": piece("torn", side, before, centre), "beyond": piece("torn", back, beyond, centre)}
    listed = {"torn": corners}
    beside = {"near": [], "beyond": []}
    neighbours = [torn.patch(own[k], *size) for k in (here - 1, here + 1) if 0 <= k < len(own)]
    another = lambda sheet: sheet.valid.mean() >= 0.3 and min(apart(sheet)) > SAME_UM and np.median(apart(sheet)) < 600
    neighbours = [(corners, sheet) for corners, sheet in neighbours if another(sheet)]
    if neighbours:
        listed["neighbour"], other = neighbours[np.random.default_rng([kind.seed, i]).integers(len(neighbours))]
        u, v = (x + 1.25 for x in other.nearest(lines[2].mean(0))[1][:: 1 if side == "below" else -1])
        pieces["neighbour"] = piece("neighbour", back, u, v)
        beside = {
            name: lying_on(sheets, line(other, side, at, np.arange(v - 300, v + 300, 8)))
            for name, at in (("near", u - pixels(kind.gap_mm)), ("beyond", u))
        }
    return {
        "name": f"{kind.name} {i}", "kind": kind.name, "gap_mm": kind.gap_mm, "pieces": pieces, "candidates": list(patches),
        "torn": {name: [n for n, d in distances.items() if d[k] <= SAME_UM] for k, name in ((1, "near"), (2, "beyond"))},
        "neighbour": beside, "sheets": listed | {name: corners for name, (corners, _) in patches.items()},
    }  # fmt: skip


def lying_on(sheets, points):
    """The sheets that some points lie on."""
    return [name for name, sheet in sheets.items() if len(points) and np.median(sheet.distance(points)) * VOXEL_UM <= SAME_UM]


def line(sheet, side, u, places):
    """The points of a sheet along a line beside the gap."""
    points = [sheet.node(*((u, v) if side == "below" else (v, u))) for v in places]
    return np.array([p for p in points if p is not None])


if __name__ == "__main__":
    main()
