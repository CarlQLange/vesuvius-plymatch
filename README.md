# plymatch

#### Humans.txt

Here’s the part I, [Carl Lange](https://redfloatplane.lol), actual human being with appendages and blood, wrote. It may contain dangerous hallucinations or unchecked reward hacking.

plymatch is a tool that tries to solve the issue of following the broken sheets of rolled papyrus as seen face-on, by looking at the weave pattern and matching it across breaks ([samesheet](https://github.com/CarlQLange/vesuvius-samesheet) is the other direction). Basically, it’s got two extremely small (small in modern terms, like 90k weights) convnet NNs (each trained on either PHerc 139 or 172 and cross-tested) of which you use the average score and some heuristics around the pipeline.

It achieves (what claude tells me is) close to or exceeding the best results for this particular issue so far ([fibrejoin](https://github.com/rotem4997/fiberjoin) by Rotem Ashkenazi). fibrejoin doesn’t use a NN so that is the tradeoff, because here we use two of them. But they are extremely small and were trained and run without GPUs. We use some aspects of fibrejoin for our pipeline, thank you fibrejoin, and the original idea certainly didn’t come from me or Claude, thank you all the contributors and academics who actually know what they are doing and enable rank amateurs such as myself to have any input into this process at all.

bottom line: imo, there’s not a lot of invention here, it’s basically just a little ML in place of traditional CV. Maybe low-hanging fruit but it does perform pretty well. My own wish for novel invention maybe makes me a little down on this, but on the other hand, the ends justify the means even if the means are kinda boring (mean/AI regression to the mean joke left as exercise to the reader)

Here’s the code and weights, and the setup to retrain if needed, and I also republished the training data on S3 since it’s a pretty big download just to throw away most of it. Details below.

***Claude slop below. It’s readable but be warned.***

---

When you unroll a Herculaneum scroll in software, you follow each sheet of papyrus through the scan. Where a sheet is badly cracked it's easy to carry on along the wrong one, because there are several others within a fraction of a millimetre. plymatch looks at the papyrus fibres on both sides of the break and ranks the nearby sheets by how well they match. It can also join two pieces, if each side picks the other.

No GPU needed.

![A sheet of PHerc. 139 seen from the front, first its fibres close up, then where it breaks up, then four sheets it could carry on as](docs/problem.jpg)

This is a sheet in PHerc. 139, flattened out so you're looking at its face. The numbered strips start about 3 mm below the edge of the break. The answer is number 2. Here you can also see the big crack carry on into it. You can't count on a clue like that, so plymatch goes by the fibres.

## How it works

Papyrus is two layers of reed strips, one laid across the other, so every sheet has its own pattern of thick and thin fibres. Fibres that run into the break should come out the other side in the same places.

![The broken sheet above each tool's choice, and plymatch's score for all 11 sheets](docs/fibres.jpg)

This is the same break, closer up. It shows 6 mm of the 24 mm that were compared, where plymatch's choice matched best, with each sheet slid sideways to its best fit. Look at the fibres running up and down. It's hard to judge a match by eye, which is why plymatch scores the whole 24 mm.

For each break, plymatch:

1. Cuts 4 mm of papyrus from each side of the surface volume (the scan flattened along the traced sheet), 15 layers deep.
2. Follows the fibres as they lean, so each one stays in its place.
3. Turns each side into a pattern with a small neural network.
4. Finds the best alignment of the two patterns. The sideways shift is allowed to change smoothly along the break.
5. Compares that score with what the same two strips get when they're put together wrongly.

You get a strength for each sheet, which is how many standard deviations the match is above chance. plymatch then weighs that against how close the sheet is to where the scan leads, and gives each sheet a chance of being the right one. The weighing rule is fiberjoin's, with the weights fitted to plymatch's strengths.

There are two networks, 370 KB each, one trained on PHerc. 139 and the other on PHerc. 172. They learned from whole sheets with a gap blanked out, where the wrong answers were the neighbouring sheets. The weights are in the package, and you can [train them again](docs/rebuilding.md#training).

## Results

On 137 tears in three scrolls, plymatch picks the right sheet 106 times. [fiberjoin](https://github.com/rotem4997/fiberjoin) by Rotem Ashkenazi, the best public tool we know of for this, gets 78. plymatch also joined 12 of 38 badly cracked places in Scroll 1, where fiberjoin joined 2. Neither made a wrong join.

plymatch is built on fiberjoin, and replaces the part that reads the fibres. The full numbers and the caveats are in [docs/results.md](docs/results.md).

### Picking the sheet

fiberjoin's author published the list of tears. PHerc. 139 and 172 are each scored only with the network trained on the other one, and neither network has seen the other two scrolls. When we drew plymatch's strips again from the scan, to be sure it wasn't recognising the trace instead of the fibres, it still led 94 to 78.

How often each tool picks the right sheet:

| Scroll | Tears | plymatch | fiberjoin |
|---|---|---|---|
| PHerc. 1667 | 51 | **88%** | 57% |
| PHerc. 139 | 66 | **73%** | 62% |
| PHerc. 172 | 20 | **65%** | 40% |
| PHerc. 9B | 21 | 81% | 81% |

![One square for each of the 158 tears, by which tool was right](docs/every-tear.jpg)

The 137 are the first three rows. Here "tear" means that breaks cut at least 40% of the lines across a 2 or 3 mm gap (60% on PHerc. 172), so some papyrus can still cross it. "Right" means the same as the published trace.

![Three tears where the tools chose differently, one per scroll](docs/compare.jpg)

These are slices through three tears, seen edge on. They're the first in each scroll's list where the tools disagreed and one was right. Over the three scrolls, 38 tears went to plymatch alone and 10 to fiberjoin alone. There are four that plymatch got wrong in [docs/results.md](docs/results.md#mistakes).

### Joins

These are the 38 badly cracked places in Scroll 1, which neither tool was built on. "Badly cracked" is the same 40% as above.

| | Right joins, plymatch | Right joins, fiberjoin | Wrong joins, either tool |
|---|---|---|---|
| fiberjoin 0.6.0 | **10** | 0 | 0 of 33 |
| fiberjoin 0.7.0, finer grid | **12** | 2 | 0 of 33 |

plymatch uses fiberjoin to follow the sheet through the scan, so both tools had the finer grid in the second row. fiberjoin's author chose that grid on other parts of this scroll. The package still uses 0.6.0. The rest of the places stay open, and most of the joins are where the sheet is least broken.

![Two places in Scroll 1, one joined and one left open](docs/join.jpg)

In the upper one each side picks the other, so plymatch joins them. In the lower one the right side is 92% sure of the wrong sheet, but the left side doesn't agree, so it stays open. We picked these two to show how it works.

Use `match` to rank sheets, and `join` to act on them, because it only goes ahead when both sides agree. Look at a join in the scan before you rely on it.

## Install

You need Python 3.12 or later. From this folder:

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install .
```

The first line gets the CPU build of PyTorch. If you skip it on Linux, pip also downloads about 5 GB of GPU libraries.

This installs fiberjoin too, pinned to the version we measured with.

## Try it

This ranks the 11 sheets it could carry on as in the pictures above. The list of tears is in fiberjoin's repo, and the scan and traces are read from the Vesuvius Challenge's public store.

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

You can rebuild the main figures from the public scans, and train the networks again. Networks we retrained this way get 103 of the 137. Cutting the training data out of the scans downloads roughly 250 GB for one network and 150 GB for the other, so we've put the cuts up too, about 2.2 GB each:

- [PHerc. 139](https://redfloatplane-vesuvius-public.s3.fr-par.scw.cloud/plymatch-cuts/0139.tar)
- [PHerc. 172](https://redfloatplane-vesuvius-public.s3.fr-par.scw.cloud/plymatch-cuts/0172.tar)
- [What's in them](https://redfloatplane-vesuvius-public.s3.fr-par.scw.cloud/plymatch-cuts/README.md)

The retrained networks learned from exactly these files. The weights in the package came from an earlier set of cuts. [docs/rebuilding.md](docs/rebuilding.md) has the commands.

## Credits

Matching fibres like a barcode isn't our idea. fiberjoin credits a "fiber fingerprint" described on the Vesuvius Challenge Discord by David and Sean, along with Kendra, Qual, waldkauz, and Diego-dcv. [reunite](https://github.com/JoshWright22/reunite) uses fibre patterns to pair up the sheets in the two halves of PHerc. 846. Outside the Challenge, [a 2021 paper](https://cris.haifa.ac.il/en/publications/machine-learning-based-assembly-of-fragments-of-ancient-papyrus/) matched loose papyrus fragments by their threads with a neural network.

The tears, their candidates, the code that reads traces, and the weighing rule come from fiberjoin by Rotem Ashkenazi (MIT). Following a sheet through the scan is [Papyrus Profile Transport](https://github.com/r-echeverri/papyrus-profile-transport) (MIT), as included in fiberjoin. The scans and traces are the Vesuvius Challenge's, and they're [CC BY-NC 4.0](https://scrollprize.org/data). So are the training cuts, since they're made from the scans. plymatch is MIT, weights included.
