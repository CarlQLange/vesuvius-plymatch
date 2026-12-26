# plymatch

Software that unrolls a Herculaneum scroll from its scan follows each sheet of papyrus through the roll. Where a sheet is badly cracked or broken it can lose its place, because several other sheets lie within a fraction of a millimetre. plymatch compares the papyrus fibres on both sides of the break and ranks the nearby sheets by how well each one carries the pattern on. It can also join two pieces, which it does only when each side leads to the other.

It runs on an ordinary processor, with no graphics card.

![A slice along PHerc. 139, and a close-up in which a sheet breaks up and 11 lie beyond the break](docs/problem.jpg)

The yellow line is a sheet that has been traced as far as the break. The white lines are the 11 traced sheets on the far side. This is the first PHerc. 139 tear in the list we test on.

## How it works

Papyrus is made of two layers of reed strips, one laid across the other, so every sheet has its own pattern of thick and thin fibres. The fibres that run towards the tear should pick up again on the far side, in the same places and with the same spacing.

![The broken sheet above each tool's choice, and plymatch's score for all 11 sheets](docs/fibres.jpg)

This is the same tear, seen from the front of the sheet. The pictures show 6 mm of the 24 mm that were compared, at the place where plymatch found its choice most alike, with each sheet slid sideways to where it fits best. The fibres that count are the ones running up and down. They're hard to judge by eye, so take the picture as an illustration of what is compared and not as proof.

For each tear, plymatch

1. cuts 4 mm of papyrus on each side out of the surface volume (the scan flattened along the traced sheet), 15 layers deep,
2. follows the fibres as they lean, so that each one keeps its place,
3. turns each side into a pattern with a small neural network,
4. finds the best alignment of the two patterns, letting the sideways shift change smoothly along the tear,
5. compares that with what the same two strips score when they're put together wrongly.

The result is a strength: how many standard deviations the match stands above chance. plymatch then weighs the strength against how close each sheet lies to where the scan leads, using fiberjoin's rule with weights fitted to its own strengths, and gives each sheet a chance of being the right one.

There are two networks of 370 KB each, one trained on PHerc. 139 and one on PHerc. 172. They learned from whole sheets with a gap blanked out, where the wrong answer was a neighbouring sheet at the same place. The weights come with the package, and so does the code to [train them again](#train-the-networks-again).

## Results

We compare against [fiberjoin](https://github.com/rotem4997/fiberjoin) by Rotem Ashkenazi, the best public tool we know of for this job. plymatch is built on it. fiberjoin found the tears, listed the sheets to choose from, and worked out how to follow a sheet through the scan and weigh the two clues. What plymatch changes is the reading of the fibres.

Nothing here shows that a whole unrolling gets better. We tried cutting a published unrolling of PHerc. 1667 wherever the fibres stopped matching, and that failed: the unrolling's own confidence did the job better.

### Picking the sheet

On 137 places fiberjoin's author published as tears, in three scrolls, plymatch picks the right sheet 106 times, against 78 for fiberjoin, the best public tool we know of. When we redrew plymatch's strips separately from the scan, it still led, 94 to 78.

![One square for each of the 158 tears, by which tool was right](docs/every-tear.jpg)

A tear here is a 2 or 3 mm stretch of traced sheet where breaks of 0.4 mm or more cut at least 40% of the lines across it, measured over 12 mm (60% on PHerc. 172). So some papyrus can still cross it. Of the ten places in Scroll 1 that plymatch joined, further down, only one is torn right through.

fiberjoin published 158 tears it had measured in four scrolls, with the sheets to choose from and its own answers, which are the ones used here. They date from version 0.3.0, and the current version still reports the same figures. Both tools have the same tears, sheets, strip sizes and form of weighing rule. In the table each pair is fiberjoin / plymatch.

| Scroll | Tears | By chance | Right by fibres only | Right with the scan |
| --- | --- | --- | --- | --- |
| PHerc. 1667, never trained on | 51 | 8 | 23 / **44** | 29 / **45** |
| PHerc. 139, using the network from 172 | 66 | 7 | 27 / **44** | 41 / **48** |
| PHerc. 172, using the network from 139 | 20 | 3 | 6 / **13** | 8 / **13** |
| PHerc. 9B, never trained on | 21 | 5 | 6 / **11** | 17 / 17 |

The gain isn't the same everywhere. On PHerc. 9B there is none once the scan is followed too, which is why the 137 leaves it out. On PHerc. 139 alone the gain could be luck.

fiberjoin set aside 239 tears in the first three scrolls for its own test and could measure 137 of them. The others had too little papyrus beside the tear, or the right sheet couldn't be compared.

fiberjoin's author also ran [windcon](https://github.com/praysimanjuntak/windcon), which follows sheets through slices of the scan, on these tears. On the 137 it joined 10 right and 1 wrong, where fiberjoin was sure of 17, all right, and plymatch of 44, with 42 right. windcon wasn't made to jump gaps this size. It can also try tears the other two can't measure, and joined 6 right and 4 wrong of those 102.

"Right" means the same as the published trace, which can be wrong.

The 94 comes from a check on ourselves. The right answer is usually the broken sheet's own trace beyond the tear, so both sides were traced and rendered together, and a network might recognise that and not the fibres. So every strip of the 137 tears was drawn again from the scan, each with its own random ripple and its own grid. fiberjoin's 78 is still on the undisturbed strips. Part of the drop from 106 may be the ripple blurring the fibres, and part may be help plymatch had from the shared rendering.

![Three tears where the tools chose differently, one per scroll](docs/compare.jpg)

These are slices through three tears, seen edge on. In each scroll we took the first tear in fiberjoin's list where the tools chose different sheets and one was right. plymatch happens to be right in all three. Over the three scrolls, 38 tears went to plymatch alone and 10 to fiberjoin alone. The traces are smooth, so the lines leave the papyrus in places.

### Where it's wrong

![Four tears plymatch got wrong](docs/wrong.jpg)

The top one is the mistake it was surest of, at 99%. fiberjoin chose the same sheet, less surely. The published trace runs together with the sheet both tools chose 2 to 3 mm past the tear, so the published answer may be at fault here, but we count it as our mistake. The other three are the first tear in each scroll's list that fiberjoin got right and plymatch got wrong.

plymatch can be sure and wrong. We call a tool sure at a chance of 80%. plymatch was sure of 47 of the 158 tears and right in 45, where fiberjoin was sure of 20 and right in all of them. With the right sheet taken off the list, plymatch was wrongly sure in 2 of 158 and fiberjoin in none. So use `match` to rank sheets and `join` to act on them, and look at a join in the scan before you rely on it.

### Joining the pieces

At 38 badly cracked places in Scroll 1, a scroll neither tool was built on, plymatch made 10 right joins and fiberjoin none. Neither made a wrong one in 33 tries. With the best setting for each, chosen afterwards, it's 15 against 8 or 9. At each place, breaks cut at least 40% of the lines across the gap, measured over 12 mm.

Most of the joins were where the sheet is least broken. By the share of lines cut, plymatch joined 8 of 23 places at 40 to 60%, 1 of 8 at 60 to 80% and 1 of 7 above that. Its lead in ranking the right sheet first holds at all three: 48 against 38 of 62, 24 against 14 of 32 and 16 against 11 of 22. Those count single rankings, up to three a place: one from each side of the break, and one from the neighbouring sheet.

![Two places in Scroll 1, one joined and one left open](docs/join.jpg)

In the upper one each side picks the other, so plymatch joins them. In the lower one the left side picks the correct sheet and the right side is 92% sure of the sheet beside it, so it stays open. The correct sheet wasn't on the right side's list, and one side alone can be sure and wrong when that happens. We chose the upper one because the hole is easy to see, and the lower one because it shows why both sides are asked. They aren't typical.

- Scroll 1 is PHerc. Paris 4. The broken sheet came from one set of the organisers' traces and all the sheets to choose from came from another, so a sheet couldn't be recognised by its own trace.
- "Right" is where the two sets agree. 29 of the first 74 places were left out because they don't, and those may be the hardest ones.
- Most places stay open: 28 of the 38. We drew 45, and at the other 7 one side or both couldn't be measured.
- The wrong joins on offer led to a neighbouring sheet. None made in 33 still allows a true rate of up to about 9%.
- fiberjoin's version here was 0.6.0. It is cautious, and its bar for being sure wasn't set for this test. At 6 or 7 of the 10 places plymatch joined, depending on whose surface images it's given, fiberjoin also led to the right sheet from both sides and wasn't sure enough to join. That's why the best setting for each is given too.
- Where 2 mm of whole papyrus was hidden instead, plymatch made 16 right joins of 25 and fiberjoin 5, with none wrong of 23 for either. With the best setting for each, chosen afterwards, it's 17 against 10. How often each ranks the right sheet first is too close to call there, 60 against 54 of 70.
- These are single joins.

## Install

Python 3.12 or later. From this folder:

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install .
```

The first line gets PyTorch for an ordinary processor. Without it, pip on Linux also fetches about 5 GB of graphics card libraries.

This installs fiberjoin too, which reads the traces and surface volumes. It is held at the version the figures here were made with.

## Try it

This ranks the 11 sheets of the tear in the pictures above. fiberjoin's repository has the list of tears, and the scan and traces are read from the Vesuvius Challenge's public store.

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

Each sheet comes with its chance of being the one and the strength of its fibres, likeliest first. The last figure is the chance that none of them is right. `match` uses both networks, and one of them learned from this scroll. The table and pictures use only the other, which `match(..., networks=trained()[1:])` does too, with `trained` from `plymatch.network`. It gives this sheet a strength of 8.2.

## Use it on your own traces

```python
from fiberjoin.extend import CT
from fiberjoin.segment import Segment
from plymatch import match

source = Segment("w030", mesh, volume, voxel_um=2.399, level=3, layer_step=4)
scan = CT(scan, 0.25)
answer = match(source, [source, *others], side="below", edge=5210, centre=3400, gap_mm=3.0, scan=scan)
```

- `mesh` is a tifxyz folder and `volume` its surface volume (OME-Zarr), on disk or at a web address.
- `level` is the level of the surface volume to read. Choose it so that a pixel is about 19 µm. plymatch reads the next finer level itself.
- `CT` takes one level of the scan the sheets were traced on. The number after it turns mesh coordinates into voxels of that level.
- `side` is where the missing part lies: `below`, `above`, `right` or `left`.
- `edge` is the last pixel before the tear, and `centre` the place along it.
- The broken sheet is on its own list of candidates because its trace may already go on past the tear. Leave it out if it doesn't.

To decide whether two pieces join, give both, each with its own last pixel and the side its missing part lies on:

```python
from plymatch import Piece, join

join(Piece(source, "below", 5210, 3400), Piece(other, "above", 5366, 3400), [source, other, *others], gap_mm=3.0, scan=scan)
# {"join": ..., "chance": ...}
```

It joins them if each picks the other and the two are at least 80% likely together.

For the fibres alone, without the scan:

```python
from plymatch import Gap, strengths

strengths(source, others, Gap("below", edge=5210, centre=3400, gap_mm=3.0, strip_mm=(48, 5)))
```

`strip_mm` is how wide a strip to compare along the tear, and how far it reaches away from it. It matters a lot: one tear in PHerc. 1667 has a strength of 13.9 with the largest strip and 7.5 with the smallest. Use (48, 5) where there's enough papyrus, then (48, 3), then (24, 3). `match` chooses this for you, by fiberjoin's rule, and the table above used the same choice.

Ranking takes about half a minute to two minutes a tear, joining twice that, and each reads a few hundred MB of surface volume. If you give the segments a cache folder, it will grow large.

## Rebuild the figures

With the fiberjoin clone from above, this rebuilds the table. It takes a while and streams a lot of data:

```
plymatch-tears fiberjoin scores.json
```

This rebuilds the 94. It draws every strip from the scan and takes a few hours, with about 3 GB of memory for each worker:

```
plymatch-redraw fiberjoin redrawn.json
```

This repeats the first 12 of the 45 badly cracked places in Scroll 1:

```
plymatch-joins traces answers.json
```

They're listed in the random order they were drawn in, so the first 12 aren't picked for how they come out. Expect plymatch to make 3 right joins of the 11 that can be tried and fiberjoin none, with none wrong of 8. It takes about half an hour with two workers, after fetching about 1.5 GB of traces, which take 5 GB on disk. `--all` does all 70 places, hidden gaps included, in a few hours. Each worker needs about 4 GB of memory, with 2 GB more for the command itself, and 6 GB of disk. The disk space is given back at the end, but a run that is stopped leaves its files in the temporary folder.

`python -m plymatch.choose traces` draws the 70 places again by the rule and the random seeds that were fixed before the test, and checks them against the list that comes with plymatch.

All of these commands skip what is already in their JSON file, so they can be stopped with Ctrl-C and started again. To score other networks, give a new file name, or the old strengths are used.

## Train the networks again

```
python -m plymatch.train 0139 retrained
python -m plymatch.train 0172 retrained
```

Each command cuts examples from 800 places in the public scans and trains one network for 1,500 steps. **It downloads a lot**: roughly 250 GB for PHerc. 172 and 150 GB for PHerc. 139, going by what part of a run fetched. It keeps only 2.2 GB of that for each scroll. On a fast connection, cutting takes about 45 minutes with the usual three workers and took half an hour with `--workers 6`. Training then takes about 5 minutes on four processor cores. Allow about 4 GB of memory. The cutting can be stopped with Ctrl-C, and the same command carries on from there.

To use the result, copy it over the one in this folder and install again:

```
cp retrained/trained-on-*.pt src/plymatch/
pip install --force-reinstall --no-deps .
```

`plymatch-tears` with a new file name then scores the tears with your networks.

The networks that come with plymatch were trained with an earlier version of this code, with the same design, so new ones won't be identical. We trained both again with these commands, and on the 137 tears they pick the right sheet 103 times, where the ones in the package get 106 and fiberjoin 78. By fibres alone it's 98, 101 and 56. With the right sheet taken off the list, the new pair was wrongly sure 3 times in the 137, against 2. We haven't repeated the Scroll 1 joins with the new pair.

While it trains, it prints the loss, which jumps about, and how often a sheet's own far side beats a neighbour's on wraps it hasn't trained on. The networks in the package get about 86% (PHerc. 139) and 81% (PHerc. 172), and a good run ends within a couple of points of that.

## Credits

Matching the fibres of a sheet like a barcode isn't our idea. fiberjoin credits a "fiber fingerprint" described on the Vesuvius Challenge's Discord by David and Sean, along with Kendra, Qual, waldkauz and Diego-dcv. [reunite](https://github.com/JoshWright22/reunite) uses fibre patterns to pair the sheets of the two halves of PHerc. 846. Outside the Challenge, [a 2021 paper](https://cris.haifa.ac.il/en/publications/machine-learning-based-assembly-of-fragments-of-ancient-papyrus/) matched loose papyrus fragments by their threads with a neural network.

The tears, their candidates, the reading of traces and the weighing rule come from fiberjoin by Rotem Ashkenazi (MIT). Following a sheet through the scan is [Papyrus Profile Transport](https://github.com/r-echeverri/papyrus-profile-transport) (MIT), as included there. The scans and traces are the Vesuvius Challenge's.
