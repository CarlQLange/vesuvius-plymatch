"""Rebuild the table in the README from fiberjoin's published tears."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
from multiprocessing import active_children, get_context
from pathlib import Path

import numpy as np
import torch
from fiberjoin.core import MIN_CONFIDENCE, WEIGHTS, combine
from fiberjoin.segment import Segment

from .match import probabilities, strengths
from .network import trained
from .strips import Gap, published

TEARS = {
    "PHerc1667": "held_out_tears_PHerc1667.json",
    "PHerc0139": "held_out_tears_PHerc0139.json",
    "PHerc0172": "held_out_tears_PHerc0172.json",
    "PHerc0009B": "new_scroll_tears_PHerc0009B.json",
}
UNSEEN = {"PHerc0139": [1], "PHerc0172": [0]}  # the network that didn't train on the scroll; both elsewhere


def main():
    clone, scores = measured_by(measured, "plymatch-tears", __doc__, TEARS)
    table(clone, scores, TEARS)


def measured_by(measure, name, about, scrolls):
    """Measure every tear of some scrolls, as the command line asks. Gives the fiberjoin clone and the strengths."""
    parser = argparse.ArgumentParser(prog=name, description=about)
    parser.add_argument("fiberjoin", type=Path, help="a clone of the fiberjoin repository")
    parser.add_argument("scores", type=Path, help="JSON file of strengths; tears already in it aren't measured again")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    jobs = {f"{s} {i}": (args.fiberjoin, s, i) for s in scrolls for i in range(len(tears(args.fiberjoin, s)))}
    return args.fiberjoin, resumed(measure, jobs, args.scores, args.workers)


def resumed(measure, jobs, path, workers):
    """Measure the named jobs that the JSON file at `path` doesn't hold yet, and add them to it as they finish."""
    done = json.loads(path.read_text()) if path.exists() else {}
    left = {name: job for name, job in jobs.items() if name not in done}
    with ProcessPoolExecutor(workers, get_context("spawn"), initializer=torch.set_num_threads, initargs=(1,)) as pool:
        running = {pool.submit(measure, job): name for name, job in left.items()}
        try:
            for finished in as_completed(running):
                done[running[finished]] = finished.result()
                path.write_text(json.dumps(done, indent=1) + "\n")
                print(f"{len(done)} of {len(jobs)}", end="\r", flush=True)
        except BaseException:  # Ctrl-C too: otherwise the pool would work through every job that's left before it stops
            pool.shutdown(wait=False, cancel_futures=True)
            for worker in active_children():
                worker.terminate()
            raise
    return done


@cache
def tears(clone, scroll):
    return json.loads((clone / "results/0.3.0" / TEARS[scroll]).read_text())["trials"]


@cache
def described(clone, scroll):
    return json.loads((clone / f"examples/tears/{scroll}.json").read_text())


@cache
def sheet(clone, scroll, name):
    about = described(clone, scroll)
    one = next(s for s in about["segments"] if s["name"] == name)
    return Segment(name, one["mesh"], one["volume"], about["voxel_um"], about["level"], None, about.get("layer_step", 1))


def measured(job, layers=published):
    clone, scroll, i = job
    tear = tears(clone, scroll)[i]
    gap = Gap(tear["side"], tear["edge"], tear["centre"], tear["gap_mm"], tuple(tear["strip_mm"]))
    networks = [trained()[k] for k in UNSEEN.get(scroll, (0, 1))]
    candidates = [sheet(clone, scroll, name) for name in tear["names"]]
    return [round(float(s), 4) for s in strengths(sheet(clone, scroll, tear["source"]), candidates, gap, networks, layers)]


def outcome(tear, ours):
    """For both tools: right by fibres, right with the scan, sure, sure and right, and sure with the right sheet gone."""
    right, distance = np.array(tear["right"]), np.array(tear["from_extension_um"])
    for strength, weigh in ((np.array(tear["strength"]), lambda s, d: combine(s, d, WEIGHTS)), (np.array(ours), probabilities)):
        chance = weigh(strength, distance)[:-1]
        first = right[chance.argmax()]
        sure = (chance[right].sum() if first else chance.max()) >= MIN_CONFIDENCE
        fooled = weigh(strength[~right], distance[~right])[:-1].max(initial=0) >= MIN_CONFIDENCE
        yield [right[strength.argmax()], first, sure, sure and first, fooled]


def table(clone, scores, scrolls):
    print("| Scroll | Tears | By chance | Fibres only | With the scan | Right when sure | Sure with the right sheet gone |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    total, count, chance = np.zeros((2, 5), int), 0, 0
    for scroll in scrolls:
        found = tears(clone, scroll)
        result = np.array([list(outcome(t, scores[f"{scroll} {i}"])) for i, t in enumerate(found)], int).sum(0)
        by_chance = sum(np.mean(t["right"]) for t in found)
        row(scroll, len(found), by_chance, result)
        total, count, chance = total + result, count + len(found), chance + by_chance
    row("All", count, chance, total)
    print("Each pair is fiberjoin / plymatch.")


def row(name, count, chance, result):
    theirs, ours = result
    pair = lambda i: f"{theirs[i]} / {ours[i]}"
    sure = f"{theirs[3]} of {theirs[2]} / {ours[3]} of {ours[2]}"
    print(f"| {name} | {count} | {chance:.0f} | {pair(0)} | {pair(1)} | {sure} | {pair(4)} |")


if __name__ == "__main__":
    main()
