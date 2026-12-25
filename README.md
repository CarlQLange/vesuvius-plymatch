# plymatch

When a traced sheet of a Herculaneum scroll is torn, several nearby sheets could be its other half. plymatch compares the papyrus fibres on both sides of the tear and says how well each candidate carries them on. It runs on an ordinary processor.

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

## How good it is

[fiberjoin](https://github.com/rotem4997/fiberjoin) published 158 real tears with their candidates and its own answers. These are the same tears, the same candidates and the same rule for weighing fibres against where the scan leads. Only the reading of the fibres differs.

| Scroll | Tears | By chance | Fibres only: fiberjoin / plymatch | With the scan: fiberjoin / plymatch |
| --- | --- | --- | --- | --- |
| PHerc. 1667, never trained on | 51 | 8 | 23 / **44** | 29 / **45** |
| PHerc. 139, using the network from 172 | 66 | 7 | 27 / **44** | 41 / **48** |
| PHerc. 172, using the network from 139 | 20 | 3 | 6 / **13** | 8 / **13** |
| PHerc. 9B, never trained on | 21 | 5 | 6 / **11** | 17 / 17 |

- On PHerc. 9B it adds nothing once the scan is followed too, and on PHerc. 139 alone the gain could be luck.
- When it was sure, it was right 42 times out of 44. fiberjoin was sure less often, and right 17 times out of 17. So don't join sheets on its word alone.
- The right answer is usually the torn sheet's own trace on the far side of the tear. A network could be helped by the two sides having been traced and rendered together. In 18 tears a separate trace of the right sheet was available, and it did no worse there.
- "Right" means the same as the published trace, which can be wrong.

## Install

Python 3.12 or later.

```
pip install .
```

This installs fiberjoin too, which reads the traces and surface volumes.

## Use

```python
from fiberjoin.segment import Segment
from plymatch import Gap, probabilities, strengths

torn = Segment("w030", mesh, volume, voxel_um=2.399, level=3, layer_step=4)
candidates = [torn, *others]

gap = Gap(side="below", edge=5210, centre=3400, gap_mm=3.0)
strength = strengths(torn, candidates, gap)
```

`mesh` is a tifxyz folder and `volume` its surface volume (OME-Zarr), on disk or at a web address. `edge` is the last pixel before the tear, `centre` the place along it, and `side` where the missing part lies: `below`, `above`, `right` or `left`. Choose the level so that a pixel is about 19 µm; plymatch reads the next finer level itself.

`probabilities(strength, distance_um)` weighs the strengths against how far each candidate lies from where the scan leads the sheet, in micrometres, which fiberjoin works out. The last value it returns is the chance that none of them is right.

One tear takes about half a minute to two minutes, and reads a few hundred MB of surface volume. If you give the segments a cache folder, it will grow large.

## Credits

The tears, their candidates, the reading of traces and the weighing rule come from fiberjoin by Rotem Ashkenazi (MIT). Following a sheet through the scan is [Papyrus Profile Transport](https://github.com/r-echeverri/papyrus-profile-transport) (MIT), as included there. The scans and traces are the Vesuvius Challenge's.
