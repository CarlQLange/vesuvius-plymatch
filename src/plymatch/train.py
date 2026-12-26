"""Train one of the two networks again, from the public scans and traces of one scroll.

An example is a place where a sheet is whole. A gap is left out, and the network has to tell the sheet's own far side from
the neighbouring sheets at the same place, and from the far sides of the other examples it sees at the same time.
"""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
import torch
from fiberjoin.segment import Segment, View
from torch.nn.functional import cross_entropy

from .match import across_from
from .network import CHUNK, CONTEXT, HALVED, Matcher
from .strips import PIXEL_UM, Gap, along_fibres, both_sides, carried_on
from .tears import resumed

BUCKET = "s3://vesuvius-challenge-open-data"
SCROLLS = json.loads((Path(__file__).parent / "wraps.json").read_text())
HELD_OUT = 2  # the outermost wraps, never trained on, to watch how it goes

GAPS_MM = (0.5, 1, 1.5, 2, 3, 4, 6, 8)
STRIP_MM = (40, 4)
LENGTH = 1024  # of an example, on the networks' grid
SEARCH, JITTER = 24, 16  # pixels: how far a match is looked for, and how far off it may lie at random
NEIGHBOUR_UM = 47, 560  # closer is the same sheet, and further isn't a neighbour
WHOLE = 0.95

BATCH = 8
RATE, WARM_UP = 2e-3, 50
NOISE = 0.15
REPORT = 250  # steps between looks at how it goes


def main():
    parser = argparse.ArgumentParser(prog="python -m plymatch.train", description=__doc__.split("\n")[0])
    parser.add_argument("scroll", choices=SCROLLS)
    parser.add_argument("folder", type=Path, help="where the examples and the trained network go")
    parser.add_argument("--places", type=int, default=800)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    args.folder.mkdir(parents=True, exist_ok=True)
    jobs = {f"{args.scroll} {i}": (args.folder, args.scroll, i) for i in range(args.places)}
    found = resumed(cut_out, jobs, args.folder / f"places-{args.scroll}.json", args.workers)
    examples = [example for name in jobs if found[name] for example in loaded(args.folder, *name.split())]
    print(f"\n{len(examples)} examples")
    path = args.folder / f"trained-on-{args.scroll}.pt"
    torch.save(train(examples, args.steps).state_dict(), path)
    print(f"saved {path}")


@cache
def wrap(scroll, i):
    about = SCROLLS[scroll]
    name = about["wraps"][i]
    if name is None:
        return None
    at = f"{BUCKET}/PHerc{scroll}/segments/{name}"
    mesh = f"{at}/mesh/{name.split('-')[0]}-on-{about['scan']}.tifxyz"
    return Segment(name, mesh, f"{at}/surface-volumes/{about['volume']}", about["voxel_um"])


def cut_out(job):
    """Cut examples out at one random place and keep them. Gives how many there were."""
    folder, scroll, i = job
    random = np.random.default_rng([int(scroll), i])
    count = len(SCROLLS[scroll]["wraps"])
    k = int(random.choice([k for k in range(count) if wrap(scroll, k)]))
    held_out = lambda k: k >= count - HELD_OUT
    beside = [wrap(scroll, j) for j in (k - 1, k + 1) if 0 <= j < count and held_out(j) == held_out(k)]
    source = wrap(scroll, k)
    gap = random_gap(source, random)
    if gap is None:
        return 0
    beyond = landing(source, gap)
    away = lambda sheet: sheet.nearest(beyond)[0] * sheet.voxel_um
    sheets = [source, *(sheet for sheet in beside if sheet and NEIGHBOUR_UM[0] < away(sheet) < NEIGHBOUR_UM[1])]
    examples = list(whole_parts(*both_sides(source, sheets, gap), gap))
    if examples:
        near, far, mine = (np.concatenate(parts) for parts in zip(*examples))
        np.savez(example_path(folder, scroll, i), near=near, far=far, own=mine, upright=gap.upright, held_out=held_out(k))
    return len(examples)


def random_gap(source, random):
    """A gap in the middle of traced papyrus, or None if there's none to be found."""
    for _ in range(200):
        gap_mm, side = float(random.choice(GAPS_MM)), str(random.choice(["below", "above", "right", "left"]))
        edge, centre = (int(random.integers(n)) for n in (source.shape[1:] if side in ("below", "above") else source.shape[:0:-1]))
        gap = Gap(side, edge, centre, gap_mm, STRIP_MM)
        view = View(source, side)
        u, v = view.from_pixel(*((centre, edge) if view.swap else (edge, centre)))
        far, half = (gap_mm + STRIP_MM[1]) / source.px_mm, STRIP_MM[0] / source.px_mm / 2
        around = [view.node(a, b) for a in np.linspace(u - STRIP_MM[1] / source.px_mm, u + far, 8) for b in np.linspace(v - half, v + half, 12)]
        if all(node is not None for node in around):
            return gap
    return None


def landing(source, gap):
    view = View(source, gap.side)
    u, v = view.from_pixel(*((gap.centre, gap.edge) if view.swap else (gap.edge, gap.centre)))
    height, across = gap.strip_mm[1] / source.px_mm, gap.gap_mm / source.px_mm
    return carried_on(view, u, v, round(height), u + across + height / 2)


def whole_parts(near, far, width, pixel, gap):
    """The parts of a strip with no holes, each as a near side, the far sides, and which of those is its own."""
    scale = pixel * 1000 / PIXEL_UM
    length, reach = int(width * scale) // LENGTH * LENGTH, SEARCH + JITTER
    grid = lambda strip: np.arange(length) / scale + strip.margin
    whole = lambda strip: np.stack([np.interp(grid(strip), np.arange(len(row)), row) for row in strip.covered.astype(np.float32)])
    strip, lean = along_fibres(near, pixel)
    start = round(near.margin * scale) - CONTEXT
    strip = strip[:, :, start : start + length + 2 * CONTEXT]
    if start < 0 or strip.shape[-1] < length + 2 * CONTEXT:
        return
    others = [across_from(f, lean, length, round(gap.gap_mm * 2) + 1, scale, pixel, reach) for f in far]
    near_whole, *far_whole = (whole(s) > 0.5 for s in (near, *far))
    for a in range(0, length, LENGTH):
        is_whole = lambda covered: covered[:, a : a + LENGTH].mean() >= WHOLE
        kept = [k for k, covered in enumerate(far_whole) if is_whole(covered)]
        if is_whole(near_whole) and 0 in kept:
            sides = np.stack([others[k][..., a : a + LENGTH + 2 * (reach + CONTEXT)] for k in kept])
            yield strip[None, ..., a : a + LENGTH + 2 * CONTEXT].astype(np.float16), sides.astype(np.float16), np.arange(len(kept)) == 0


def example_path(folder, scroll, i):
    return folder / f"{scroll}-{i}.npz"


def loaded(folder, scroll, i):
    """The examples of a place as (near, far sides with its own first, upright, held out)."""
    kept = np.load(example_path(folder, scroll, i))
    starts = np.flatnonzero(kept["own"])
    fars = np.split(kept["far"], starts[1:])
    return [(near, far, bool(kept["upright"]), bool(kept["held_out"])) for near, far in zip(kept["near"], fars)]


def train(examples, steps, seed=0):
    random = np.random.default_rng(seed)
    torch.manual_seed(seed)
    seen, unseen = ([e for e in examples if e[3] == held_out] for held_out in (False, True))
    net = Matcher()
    optimiser = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=0.02)
    for step in range(steps):
        for group in optimiser.param_groups:
            group["lr"] = RATE * min(1, (step + 1) / WARM_UP) * max(0.02, 0.5 * (1 + np.cos(np.pi * step / steps)))
        loss = mistaken(net, *batch(seen, random))
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        if (step + 1) % REPORT == 0 or step + 1 == steps:
            print(f"step {step + 1}, loss {loss.item():.2f}, own side beats a neighbour's {told_apart(net, unseen):.1%} on unseen wraps", flush=True)
    return net


def batch(examples, random):
    """Some examples with fibres the same way up: near sides, far sides, whose each far side is, which are the own ones."""
    upright = bool(random.integers(2))
    of_kind = [e for e in examples if e[2] == upright]
    picked = [of_kind[i] for i in random.choice(len(of_kind), BATCH, replace=False)]
    near = np.stack([near for near, *_ in picked])
    far = np.concatenate([[jittered(side, random) for side in far] for _, far, *_ in picked])
    whose = np.concatenate([[i] * len(far) for i, (_, far, *_) in enumerate(picked)])
    own = np.flatnonzero(np.diff(whose, prepend=-1))
    return varied(near, random), varied(far, random), upright, torch.tensor(whose), torch.tensor(own), int(random.integers(3, 13)), random


def jittered(side, random):
    first = int(random.integers(2 * JITTER + 1)) if random else JITTER
    return side[..., first : first + LENGTH + 2 * (SEARCH + CONTEXT)]


def varied(strips, random):
    """Slightly deeper or shallower, stronger or weaker, and noisier."""
    strips = torch.from_numpy(strips.astype(np.float32))
    for strip in strips:
        if random.random() < 0.3:
            strip.copy_(torch.roll(strip, int(random.choice([-1, 1])), 0))
        strip.mul_(float(random.uniform(0.8, 1.2)))
    return strips + torch.randn_like(strips) * NOISE


def compared(net, near, far, upright, first, chunks):
    """Every near side against every far side, over some of the strip's chunks."""
    edge, start, length = CONTEXT // HALVED, first * CHUNK, chunks * CHUNK
    near, far = (net.pattern(strips, upright)[..., edge:-edge] for strips in (near, far))
    return net.agreements(near[..., start : start + length], far[..., start : start + length + 2 * SEARCH // HALVED])


def mistaken(net, near, far, upright, whose, own, chunks, random):
    """Loss: a near side should pick its own far side among all and among its neighbours', and be picked by it."""
    first = int(random.integers(LENGTH // HALVED // CHUNK - chunks + 1))
    scores = compared(net, near, far, upright, first, chunks)
    each = torch.arange(len(near))
    beside = torch.where(whose[None] == each[:, None], scores, -1e4)
    return cross_entropy(scores, own) + 0.5 * cross_entropy(scores[:, own].T, each) + cross_entropy(beside, own)


@torch.inference_mode()
def told_apart(net, examples):
    """How often 5 mm of a sheet's own far side scores above a neighbour's. On these the shipped networks get about 86% (139) and 81% (172)."""
    wins = []
    for near, far, upright, _ in examples:
        if len(far) > 1:
            sides = torch.from_numpy(np.stack([jittered(side, None) for side in far]).astype(np.float32))
            for first in (0, 8):
                own, *others = compared(net, torch.from_numpy(near[None].astype(np.float32)), sides, upright, first, 8)[0].tolist()
                wins += [own > other for other in others]
    return float(np.mean(wins)) if wins else float("nan")


if __name__ == "__main__":
    main()
