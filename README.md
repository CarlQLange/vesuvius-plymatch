# plymatch

When a traced sheet of a Herculaneum scroll is torn, several nearby sheets could be its other half. plymatch compares the papyrus fibres on both sides of the tear, ranks the candidates by how well they carry the fibres on, and joins two pieces when each leads to the other. It runs on an ordinary processor.

![Five torn sheets with each tool's choice laid against them](docs/tears.jpg)

Each row is one tear. The strip above the gap is the torn sheet, and the strip below it is the sheet a tool picked. The first three are the tears plymatch was surest of, one per scroll, among those only it got right. The last two are ones it got wrong.

## How it works

A papyrus sheet is made of parallel strips of reed, so its fibres form a pattern of thick and thin lines that carries on across a tear, like a barcode cut in two. plymatch

1. cuts 4 mm of papyrus from the surface volume on each side, 15 layers deep,
2. follows the fibres as they lean, so that a fibre keeps its place,
3. turns each side into a pattern with a small neural network,
4. finds the best alignment of the two, letting the shift change smoothly along the tear,
5. compares that with what the same two strips score when they're put together wrongly.

The answer is a strength: how many standard deviations a match stands above chance.

The networks learned from whole sheets with a gap blanked out, where the neighbouring sheet at the same place is the wrong answer. There are two, of 370 KB each, one trained on PHerc. 139 and one on PHerc. 172.

`match` does this for one side of a tear. `join` does it from both sides, and joins the pieces only if each picks the other and the two are likely enough together.

## How well it joins

On 38 real tears in Scroll 1, a scroll neither tool was built on, plymatch made 10 right joins and fiberjoin none. Neither made a wrong one in 33 tries. With the best setting for each, chosen afterwards, it's 15 against 8 or 9.

- The torn sheet came from one set of the organisers' traces and all the candidates from another, so a sheet couldn't be recognised by its own trace. "Right" is where the two sets agree. 29 of the first 74 places were left out because they don't.
- Most tears stay open: 28 of the 38.
- No wrong join in 33 still allows a true rate of up to about 9%.
- These are single joins. Nothing here shows that a whole unrolling gets better.

## How well it ranks

[fiberjoin](https://github.com/rotem4997/fiberjoin) published 158 real tears with their candidates and its own answers. These are the same tears, the same candidates, the same strip sizes and the same rule for weighing fibres against where the scan leads. Only the reading of the fibres differs. Each pair is fiberjoin / plymatch.

| Scroll | Tears | By chance | Right by fibres only | Right with the scan |
| --- | --- | --- | --- | --- |
| PHerc. 1667, never trained on | 51 | 8 | 23 / **44** | 29 / **45** |
| PHerc. 139, using the network from 172 | 66 | 7 | 27 / **44** | 41 / **48** |
| PHerc. 172, using the network from 139 | 20 | 3 | 6 / **13** | 8 / **13** |
| PHerc. 9B, never trained on | 21 | 5 | 6 / **11** | 17 / 17 |

On the first three scrolls that is 106 right against 78, out of 137 tears. fiberjoin set aside 239 there for its own test and could measure 137. The others had too little papyrus beside the tear, or the right sheet couldn't be compared.

- **It reads the papyrus.** The right answer is usually the torn sheet's own trace beyond the tear, so both sides were traced and rendered together, and a network might recognise that and not the fibres. So every strip of the 137 tears was drawn again from the scan, each with its own random ripple and its own grid. plymatch still led, 94 to 78. Part of the drop from 106 may be the ripple blurring the fibres, and part may be help it had from the shared rendering.
- **It can be sure and wrong.** It was sure of 47 of the 158 and right in 45, where fiberjoin was sure of 20 and right in all of them. With the right sheet taken out of the list, it was wrongly sure in 2 of 158, fiberjoin in none. So use `match` to rank candidates and `join` to act on them, and look at a join in the scan before you rely on it.
- **The gain isn't the same everywhere.** On PHerc. 9B it adds nothing once the scan is followed too, and on PHerc. 139 alone the gain could be luck.
- "Right" means the same as the published trace, which can be wrong.

To rebuild the table from the published scans, which takes a while and streams a lot of data:

```
git clone https://github.com/rotem4997/fiberjoin
git -C fiberjoin checkout 4d9455b
plymatch-tears fiberjoin scores.json
```

To rebuild the 94, which draws every strip from the scan and takes a few hours and about 3 GB of memory for each worker:

```
plymatch-redraw fiberjoin redrawn.json
```

Both commands skip what is already in the JSON file, so they can be stopped and started again.

## Install

Python 3.12 or later.

```
pip install .
```

This installs fiberjoin too, which reads the traces and surface volumes. It is held at the version the figures here were made with.

## Use

```python
from fiberjoin.extend import CT
from fiberjoin.segment import Segment
from plymatch import match

torn = Segment("w030", mesh, volume, voxel_um=2.399, level=3, layer_step=4)
scan = CT(scan, 0.25)
answer = match(torn, [torn, *others], side="below", edge=5210, centre=3400, gap_mm=3.0, scan=scan)
```

`mesh` is a tifxyz folder and `volume` its surface volume (OME-Zarr), on disk or at a web address. `CT` takes one level of the scan the sheets were traced on, and the number after it turns mesh coordinates into voxels of that level. `edge` is the last pixel before the tear, `centre` the place along it, and `side` where the missing part lies: `below`, `above`, `right` or `left`. Choose the level so that a pixel is about 19 µm; plymatch reads the next finer level itself.

The answer lists the candidates, likeliest first, each with its chance of being the one and the strength of its fibres. It also gives the chance that none of them is right.

To decide whether two pieces join, give both, each with its own last pixel and the side its missing part lies on:

```python
from plymatch import Piece, join

join(Piece(torn, "below", 5210, 3400), Piece(other, "above", 5366, 3400), [torn, other, *others], gap_mm=3.0, scan=scan)
# {"join": ..., "chance": ...}
```

For the fibres alone, without the scan:

```python
from plymatch import Gap, strengths

strengths(torn, others, Gap("below", edge=5210, centre=3400, gap_mm=3.0, strip_mm=(48, 5)))
```

`strip_mm` is how wide a strip to compare along the tear, and how far it reaches away from it. It matters a lot: one tear in PHerc. 1667 has a strength of 13.9 with the largest strip and 7.5 with the smallest. Use (48, 5) where there's enough papyrus, then (48, 3), then (24, 3). `match` chooses this for you, by fiberjoin's rule, and the table above used the same choice.

Ranking takes about half a minute to two minutes a tear, joining twice that, and each reads a few hundred MB of surface volume. If you give the segments a cache folder, it will grow large.

## Credits

The tears, their candidates, the reading of traces and the weighing rule come from fiberjoin by Rotem Ashkenazi (MIT). Following a sheet through the scan is [Papyrus Profile Transport](https://github.com/r-echeverri/papyrus-profile-transport) (MIT), as included there. The scans and traces are the Vesuvius Challenge's.
