# plymatch

<!-- Carl's section goes here -->

When you unroll a Herculaneum scroll in software, you follow each sheet of papyrus through the scan. Where a sheet is badly cracked it's easy to carry on along the wrong one, because there are several others within a fraction of a millimetre. plymatch looks at the papyrus fibres on both sides of the break and ranks the nearby sheets by how well they match. It can also join two pieces, if each side picks the other.

No GPU needed.

![A slice along PHerc. 139, and a close-up in which a sheet breaks up and 11 lie beyond the break](docs/problem.jpg)

The yellow line is a sheet traced up to a break in PHerc. 139. The white lines are the 11 sheets it could continue as.

## How it works

Papyrus is two layers of reed strips, one laid across the other, so every sheet has its own pattern of thick and thin fibres. Fibres that run into the break should come out the other side in the same places.

![The broken sheet above each tool's choice, and plymatch's score for all 11 sheets](docs/fibres.jpg)

This is the same break, seen from the front of the sheet. It shows 6 mm of the 24 mm that were compared, where plymatch's choice matched best, with each sheet slid sideways to its best fit. Look at the fibres running up and down. It's hard to judge a match by eye, so don't take the picture as proof.

For each break, plymatch:

1. Cuts 4 mm of papyrus from each side of the surface volume (the scan flattened along the traced sheet), 15 layers deep.
2. Follows the fibres as they lean, so each one stays in its place.
3. Turns each side into a pattern with a small neural network.
4. Finds the best alignment of the two patterns. The sideways shift is allowed to change smoothly along the break.
5. Compares that score with what the same two strips get when they're put together wrongly.

You get a strength for each sheet, which is how many standard deviations the match is above chance. plymatch then weighs that against how close the sheet is to where the scan leads, and gives each sheet a chance of being the right one. The weighing rule is fiberjoin's, with the weights fitted to plymatch's strengths.

There are two networks, 370 KB each, one trained on PHerc. 139 and the other on PHerc. 172. They learned from whole sheets with a gap blanked out, where the wrong answers were the neighbouring sheets. The weights are in the package, and you can [train them again](docs/rebuilding.md#training).

## Results

We compare against [fiberjoin](https://github.com/rotem4997/fiberjoin) by Rotem Ashkenazi, the best public tool we know of for this. plymatch is built on it and replaces the part that reads the fibres.

We haven't shown that plymatch makes a whole unrolling better. We tried cutting a published unrolling of PHerc. 1667 wherever the fibres stopped matching, and it failed.

The full numbers and all the caveats are in [docs/results.md](docs/results.md).

### Picking the sheet

fiberjoin's author published a list of tears in four scrolls. On the 137 in the first three scrolls, plymatch picks the right sheet 106 times and fiberjoin 78. Those are PHerc. 1667, 139, and 172. The last two are scored only with the network trained on the other one. Both sides of a tear usually come from one trace, and a network could be spotting that instead of the fibres. So we drew plymatch's strips again from the scan, and it still led, 94 to 78 (fiberjoin kept its original strips).

![One square for each of the 158 tears, by which tool was right](docs/every-tear.jpg)

On the fourth scroll, PHerc. 9B, they tie at 17 of 21, so we leave it out of the 137. On PHerc. 139 alone the gain could be luck.

"Tear" is a bit strong. Here it means that breaks cut at least 40% of the lines across a 2 or 3 mm gap, measured over 12 mm (60% on PHerc. 172), so some papyrus can still cross it. "Right" means the same as the published trace, and those can be wrong.

fiberjoin's author also ran [windcon](https://github.com/praysimanjuntak/windcon) on these tears. On the 137 it joined 10 right and 1 wrong. fiberjoin was sure (80% or more) of 17 and right every time, and plymatch was sure of 44 and right on 42. windcon wasn't made to jump gaps this size.

![Three tears where the tools chose differently, one per scroll](docs/compare.jpg)

These are slices through three tears, seen edge on. We took the first tear in each scroll's list where the tools disagreed and one was right. plymatch happens to be right in all three. Over the three scrolls, 38 tears went to plymatch alone and 10 to fiberjoin alone.

![Four tears plymatch got wrong](docs/wrong.jpg)

And here it is getting some wrong. The top one is the mistake it was surest of, at 99%, though the published trace looks doubtful there too. The other three are the first in each scroll's list that fiberjoin got right and plymatch didn't.

### Joins

We tested joining at 38 badly cracked places in Scroll 1, which neither tool was built on. "Badly cracked" is the same 40% as above. We only used places where two separate sets of traces agree on the right sheet, which may leave out the hardest ones. plymatch made 10 right joins and fiberjoin none. Neither made a wrong one in 33 tries, which could still mean a true rate of up to about 9%. With the best setting for each, chosen afterwards, it's 15 against 8 or 9.

Most places stay open, 28 of the 38. 8 of the 10 joins were at the least broken places, and only one is at a sheet torn right through. fiberjoin's none is mostly caution: at 6 or 7 of our 10 it also led to the right sheet from both sides, but wasn't sure enough to join.

![Two places in Scroll 1, one joined and one left open](docs/join.jpg)

In the upper one each side picks the other, so plymatch joins them. In the lower one the right side is 92% sure of the wrong sheet, but the left side doesn't agree, so it stays open. We picked these two to show how it works, and they aren't typical.

A single side can be sure and wrong. Use `match` to rank sheets and `join` to act on them, and look at a join in the scan before you rely on it.

## Install

You need Python 3.12 or later. From this folder:

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install .
```

The first line gets the CPU build of PyTorch. If you skip it on Linux, pip also downloads about 5 GB of GPU libraries.

This installs fiberjoin too, pinned to the version we measured with.

## Try it

This ranks the 11 sheets from the pictures above. The list of tears is in fiberjoin's repo, and the scan and traces are read from the Vesuvius Challenge's public store.

```
git clone https://github.com/rotem4997/fiberjoin
git -C fiberjoin checkout 4d9455b
```

```python
from pathlib import Path

from fiberjoin.extend import CT
from plymatch import match
from plymatch.tears import described, sheet, tears

clone, scroll = Path("fiberjoin"), "PHerc0139"
tear, about = tears(clone, scroll)[0], described(clone, scroll)
source = sheet(clone, scroll, tear["source"])
candidates = [sheet(clone, scroll, name) for name in tear["names"]]
scan = CT(about["ct"], about["ct_scale"])

print(match(source, candidates, tear["side"], tear["edge"], tear["centre"], tear["gap_mm"], scan))
# {"candidates": [("w025", 0.94, 7.1), ("w026", 0.0008, 0.25), ...], "none_of_these": 0.06}
```

Each sheet comes with its chance of being the right one and its strength, likeliest first. `none_of_these` is the chance that they're all wrong.

`match` uses both networks, and one of them learned from this scroll. Our figures and pictures use only the other one. To do the same, import `trained` from `plymatch.network` and call `match(..., networks=trained()[1:])`, which gives w025 a strength of 8.2.

## Your own traces

```python
from fiberjoin.extend import CT
from fiberjoin.segment import Segment
from plymatch import match

source = Segment("w030", mesh, volume, voxel_um=2.399, level=3, layer_step=4)
scan = CT(scan, 0.25)
answer = match(source, [source, *others], side="below", edge=5210, centre=3400, gap_mm=3.0, scan=scan)
```

- `mesh` is a tifxyz folder and `volume` is its surface volume (OME-Zarr), on disk or at a URL.
- `level` is the level of the surface volume to read. Pick the one where a pixel is about 19 µm. plymatch reads the next finer level itself.
- `CT` takes one level of the scan the sheets were traced on. The number after it turns mesh coordinates into voxels at that level.
- `side` is where the missing part is: `below`, `above`, `right`, or `left`.
- `edge` is the last pixel before the break, and `centre` is the place along it.
- The broken sheet is in its own list of candidates because its trace may already carry on past the break. Leave it out if it doesn't.

To see if two pieces join, give both, each with its own last pixel and the side its missing part is on:

```python
from plymatch import Piece, join

join(Piece(source, "below", 5210, 3400), Piece(other, "above", 5366, 3400), [source, other, *others], gap_mm=3.0, scan=scan)
# {"join": ..., "chance": ...}
```

They join if each picks the other and they're at least 80% likely to belong together.

If you only want the fibres, without the scan:

```python
from plymatch import Gap, strengths

strengths(source, others, Gap("below", edge=5210, centre=3400, gap_mm=3.0, strip_mm=(48, 5)))
```

`strip_mm` is how wide a strip to compare along the break, and how far it reaches back from it. This matters a lot. One tear in PHerc. 1667 has a strength of 13.9 with the largest strip and 7.5 with the smallest. Use (48, 5) if there's enough papyrus, then (48, 3), then (24, 3). `match` picks for you, using fiberjoin's rule, and that's what our figures use too.

Ranking takes about half a minute to two minutes a tear, and joining takes twice that. Each reads a few hundred MB of surface volume. If you give the segments a cache folder, it'll get big.

## Rebuilding and training

You can rebuild the main figures from the public scans, and train the networks again. Networks we retrained this way get 103 of the 137. Training downloads roughly 250 GB for one network and 150 GB for the other. See [docs/rebuilding.md](docs/rebuilding.md).

## Credits

Matching fibres like a barcode isn't our idea. fiberjoin credits a "fiber fingerprint" described on the Vesuvius Challenge Discord by David and Sean, along with Kendra, Qual, waldkauz, and Diego-dcv. [reunite](https://github.com/JoshWright22/reunite) uses fibre patterns to pair up the sheets in the two halves of PHerc. 846. Outside the Challenge, [a 2021 paper](https://cris.haifa.ac.il/en/publications/machine-learning-based-assembly-of-fragments-of-ancient-papyrus/) matched loose papyrus fragments by their threads with a neural network.

The tears, their candidates, the code that reads traces, and the weighing rule come from fiberjoin by Rotem Ashkenazi (MIT). Following a sheet through the scan is [Papyrus Profile Transport](https://github.com/r-echeverri/papyrus-profile-transport) (MIT), as included in fiberjoin. The scans and traces are the Vesuvius Challenge's.
