# Rebuilding and training

## Rebuilding the figures

Install plymatch, then get fiberjoin's repo, which has the list of tears:

```
git clone https://github.com/rotem4997/fiberjoin
git -C fiberjoin checkout 4d9455b
```

The commands below skip anything already in their JSON file, so you can stop them with Ctrl-C and start again. If you're scoring different networks, use a new file name or you'll get the old strengths back.

The table of tears on four scrolls, which takes a while and streams a lot of data:

```
plymatch-tears fiberjoin scores.json
```

The 94 of 137 tears plymatch gets right with every strip drawn again from the scan. This takes a few hours and about 3 GB of memory per worker:

```
plymatch-redraw fiberjoin redrawn.json
```

The first 12 of the 45 badly cracked places in Scroll 1, which doesn't use the clone:

```
plymatch-joins traces answers.json
```

You should get 3 right joins of 11 for plymatch, none for fiberjoin, and none wrong of 8. The places are in the random order they were drawn in, so the first 12 aren't hand-picked. It takes about half an hour with two workers, after downloading 1.5 GB of traces (5 GB on disk). Add `--all` for all 70 places, hidden gaps included, which takes a few hours. Allow 4 GB of memory and 6 GB of disk per worker, and another 2 GB of memory for the command itself. If you stop it partway, it leaves files behind in your temp folder.

`python -m plymatch.choose traces` draws the 70 places again, with the rule and random seeds we fixed before the test, and checks them against the list in the package.

## Training

```
python -m plymatch.train 0139 retrained
python -m plymatch.train 0172 retrained
```

This downloads a lot: roughly 250 GB for PHerc. 172 and 150 GB for PHerc. 139, estimated from part of a run. It only keeps 2.2 GB per scroll.

Each command cuts examples from 800 places in the public scans, then trains one network for 1,500 steps. On a fast connection the cutting takes about 45 minutes with the default three workers, or half an hour with `--workers 6`. Training is about 5 minutes on four cores. Allow about 4 GB of memory. You can stop the cutting with Ctrl-C and run the same command to carry on.

You can skip the cutting by downloading our cuts, 2.2 GB per scroll:

```
curl -O https://redfloatplane-vesuvius-public.s3.fr-par.scw.cloud/plymatch-cuts/0139.tar
curl -O https://redfloatplane-vesuvius-public.s3.fr-par.scw.cloud/plymatch-cuts/0172.tar
mkdir retrained
tar xf 0139.tar -C retrained --strip-components 1
tar xf 0172.tar -C retrained --strip-components 1
```

Then run the two commands above, and they go straight to training. The cuts come from the scans, so they're CC BY-NC 4.0. There's a [README beside them](https://redfloatplane-vesuvius-public.s3.fr-par.scw.cloud/plymatch-cuts/README.md) that says what's in each file.

To use the new networks, copy them over the old ones and install again, from the top folder of the repo:

```
cp retrained/trained-on-*.pt src/plymatch/
pip install --force-reinstall --no-deps .
```

Then run `plymatch-tears` with a new file name to score them.

You won't get exactly the networks in the package, because those were trained with an earlier version of this code (same design). We trained both again with these commands, and the new pair picks the right sheet for 103 of the 137 tears, against 106 for the ones in the package and 78 for fiberjoin. By fibres only it's 98, 101, and 56. With the right sheet taken off the list, the new pair was wrongly sure 3 times in the 137, against 2. We haven't repeated the Scroll 1 joins with the new pair.

As it trains, it prints the loss, which jumps about, and how often a sheet's own far side beats a neighbour's on wraps it hasn't trained on. The networks in the package get about 86% (PHerc. 139) and 81% (PHerc. 172). A good run ends within a couple of points of that.
