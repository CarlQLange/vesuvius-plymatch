"""Rebuild the table of joins on Scroll 1 in the README from the public scan and traces."""

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from functools import cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from fiberjoin.core import WEIGHTS, combine
from fiberjoin.match import match_largest
from fiberjoin.segment import _read

from .drawn import Blocks, Drawn, drawn
from .join import JOIN_AT, agreed
from .match import probabilities, strengths
from .strips import Gap
from .tears import resumed

SCROLL = "s3://vesuvius-challenge-open-data/PHercParis4"
SCAN = f"{SCROLL}/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2"
SCAN_SCALE, VOXEL_UM = 0.25, 2.4
SOME = 12  # places are listed in the random order they were drawn in, so the first few aren't picked for their answers
FEWEST = 4  # candidates, as fiberjoin asks
BARS = (0, 0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.8)  # the ones that were tried
TOOLS = {"fiberjoin": partial(combine, weights=WEIGHTS), "plymatch": probabilities}


def main():
    parser = argparse.ArgumentParser(prog="plymatch-joins", description=__doc__)
    parser.add_argument("traces", type=Path, help="folder for the traces, which take about 5 GB")
    parser.add_argument("answers", type=Path, help="JSON file of answers; places already in it aren't measured again")
    parser.add_argument("--all", action="store_true", help=f"every place, and not only the first {SOME} cracked ones")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    cracked, hidden = ([place for place in places() if place["kind"] == kind] for kind in ("tear", "hidden"))
    wanted = cracked + hidden if args.all else cracked[:SOME]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(partial(trace, args.traces), {sheet[0] for place in wanted for sheet in place["sheets"].values()}))
    jobs = {place["name"]: (args.traces, places().index(place)) for place in wanted}
    answers = resumed(measured, jobs, args.answers, args.workers)
    with_answers = lambda some: [(place, answers[place["name"]]) for place in some if place in wanted]
    table("Badly cracked places, 3 mm gap", with_answers(cracked))
    if args.all:
        table("Whole papyrus with 2 mm hidden", with_answers(hidden))


@cache
def places():
    """Where the test was made: the broken sheet, its neighbour, the candidates and the right answers. `choose.py` chose them."""
    return json.loads((Path(__file__).parent / "scroll1.json").read_text())


def trace(folder, name):
    """The nodes of one trace, kept on disk so that workers share them."""
    path = folder / f"{name}.npy"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        when = name.split("-")[0]
        mesh = f"{SCROLL}/segments/{name}/mesh/{when}-on-20260411134726-2.4um.tifxyz"
        nodes = np.stack([tifffile.imread(io.BytesIO(_read(mesh, f"{axis}.tif"))) for axis in "xyz"], -1)
        partly = path.with_suffix(".part.npy")
        np.save(partly, nodes.astype(np.float32))
        partly.rename(path)
    return np.load(path, mmap_mode="r")


def measured(job):
    """What both tools find from each side of a place."""
    folder, i = job
    place = places()[i]
    with TemporaryDirectory() as chunks:
        scan = Blocks(SCAN, SCAN_SCALE, chunks)

        @cache
        def sheet(name):
            of, top, bottom, left, right = place["sheets"][name]
            return Drawn(name, trace(folder, of)[top:bottom, left:right], scan, VOXEL_UM)

        candidates = [sheet(name) for name in place["candidates"]]
        return {side: asked(sheet(piece["sheet"]), candidates, piece, place["gap_mm"], scan) for side, piece in place["pieces"].items()}


def asked(torn, candidates, piece, gap_mm, scan):
    """How well each tool finds the fibres of every candidate to match, or None where fiberjoin can't measure."""
    side, edge, centre = piece["side"], piece["edge"], piece["centre"]
    try:
        found = match_largest(torn, edge, centre, side, gap_mm, candidates, ct=scan)
    except ValueError:
        return None
    if found["extension"] != "followed" or len(found["candidates"]) < FEWEST:
        return None
    names = [c["name"] for c in found["candidates"]]
    sheets = {c.name: c for c in candidates}
    gap = Gap(side, edge, centre, gap_mm, tuple(found["strip_mm"]))
    ours = strengths(torn, [sheets[n] for n in names], gap, layers=drawn)
    return {
        "names": names,
        "from_extension_um": [c["from_extension_um"] for c in found["candidates"]],
        "fiberjoin": [c["strength"] for c in found["candidates"]],
        "plymatch": [round(float(s), 4) for s in ours],
    }


def ranked(tool, answer, without=()):
    """The candidates as (name, chance), with some taken off the list."""
    if answer is None:
        return None
    kept = [i for i, name in enumerate(answer["names"]) if name not in without]
    of = lambda key: np.array([answer[key][i] for i in kept])
    return list(zip(of("names").tolist(), TOOLS[tool](of(tool), of("from_extension_um"))[:-1])) if kept else None


def cuts(tool, place, answer):
    """The three joins offered at a place, each as the arguments of `agreed`: the right one, one to a neighbouring sheet,
    and the same with the right sheets off the list. None where one can't be tried.
    """
    near, beyond = (set(place["torn"][k]) for k in ("near", "beyond"))
    next_near, next_beyond = (set(place["neighbour"][k]) for k in ("near", "beyond"))
    from_torn, from_beyond, from_next = (answer.get(k) for k in ("torn", "beyond", "neighbour"))
    right = ranked(tool, from_torn), beyond, ranked(tool, from_beyond), near
    wrong = ranked(tool, from_torn), next_beyond, ranked(tool, from_next), near
    missing = ranked(tool, from_torn, beyond - next_beyond), next_beyond, ranked(tool, from_next, next_near - near), near
    tried = lambda cut: cut if cut[0] and cut[2] else None
    offered = next_near and next_beyond
    return tried(right), tried(wrong) if offered else None, tried(missing) if offered else None


def joined(tool, found, bar=JOIN_AT):
    """For the right joins, the wrong ones, and the wrong ones with the right sheet missing: how many were made, and offered."""
    kinds = zip(*(cuts(tool, *one) for one in found))
    made = [[agreed(*cut, bar)["join"] for cut in kind if cut] for kind in kinds]
    return [(sum(kind), len(kind)) for kind in made]


def ranked_first(tool, found):
    """How often the right sheet comes first where it's on the list, and how often that could be tried."""
    rights = lambda place: {"torn": place["torn"]["beyond"], "beyond": place["torn"]["near"], "neighbour": place["neighbour"]["near"]}
    tries = [(ranked(tool, answer.get(k)), names) for place, answer in found for k, names in rights(place).items()]
    tries = [(order, names) for order, names in tries if order and set(names) & {name for name, _ in order}]
    return sum(max(order, key=lambda c: c[1])[0] in names for order, names in tries), len(tries)


def best_bar(tool, found):
    """The most right joins at any bar that lets no wrong one through."""
    at = [joined(tool, found, bar) for bar in BARS]
    return max(right for (right, _), *wrong in at if not any(made for made, _ in wrong))


def table(title, found):
    rows = {tool: (*joined(tool, found), ranked_first(tool, found)) for tool in TOOLS}
    of = lambda i: " | ".join(f"{rows[tool][i][0]} of {rows[tool][i][1]}" for tool in TOOLS)
    print(f"\n| {title} | {' | '.join(TOOLS)} |\n| --- | --- | --- |")
    print(f"| Right joins made | {of(0)} |\n| Wrong joins made | {of(1)} |\n| Wrong joins made, right sheet off the list | {of(2)} |")
    print(f"| Right joins at the best bar without a wrong one, chosen afterwards | {' | '.join(str(best_bar(t, found)) for t in TOOLS)} |")
    print(f"| Right sheet ranked first | {of(3)} |")


if __name__ == "__main__":
    main()
