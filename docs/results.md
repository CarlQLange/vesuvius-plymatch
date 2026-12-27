# Results in full

plymatch works out which sheet of papyrus carries on across a break in a scanned scroll. We compare it against [fiberjoin](https://github.com/rotem4997/fiberjoin) by Rotem Ashkenazi, the best public tool we know of for this. It's built on fiberjoin, which found the tears, listed the candidate sheets, and worked out how to follow a sheet through the scan. plymatch replaces the part that reads the fibres.

We haven't shown that plymatch makes a whole unrolling better. We tried cutting a published unrolling of PHerc. 1667 wherever the fibres stopped matching, and it failed. The unrolling's own confidence did a better job.

## Picking the sheet

fiberjoin's author published a list of tears in four scrolls. On the 137 in the first three scrolls, plymatch picks the right sheet 106 times and fiberjoin 78.

![One square for each of the 158 tears, by which tool was right](every-tear.jpg)

Each pair in the table is fiberjoin / plymatch. Both tools get the same tears, sheets, strip sizes, and form of weighing rule. fiberjoin's answers are its published ones, from version 0.3.0. Version 0.7.0 reports the same figures.

| Scroll | Tears | By chance | Right by fibres only | Right with the scan |
| --- | --- | --- | --- | --- |
| PHerc. 1667, never trained on | 51 | 8 | 23 / **44** | 29 / **45** |
| PHerc. 139, using the network from 172 | 66 | 7 | 27 / **44** | 41 / **48** |
| PHerc. 172, using the network from 139 | 20 | 3 | 6 / **13** | 8 / **13** |
| PHerc. 9B, never trained on | 21 | 5 | 6 / **11** | 17 / 17 |

On PHerc. 9B there's no gain once the scan is followed too, which is why it's left out of the 137. On PHerc. 139 alone the gain could be luck.

"Tear" is a bit strong. Here it means a 2 or 3 mm stretch where breaks of 0.4 mm or more cut at least 40% of the lines across it, measured over 12 mm (60% on PHerc. 172). Some papyrus can still cross it. "Right" means the same as the published trace, and those can be wrong. fiberjoin set aside 239 tears in the three scrolls for testing, and could measure 137. The rest had too little papyrus beside the tear, or the right sheet couldn't be compared.

There's a catch with these tears. The right answer is usually the broken sheet's own trace, so both sides were traced and rendered together, and a network could be spotting that instead of the fibres. To check, we drew every strip of the 137 again from the scan, each with its own random ripple and grid. plymatch still led, 94 to 78, with fiberjoin on the undisturbed strips. Some of the drop from 106 may be the ripple blurring the fibres, and some may be help plymatch was getting from the shared rendering.

fiberjoin's author also ran [windcon](https://github.com/praysimanjuntak/windcon) on these tears, which follows sheets through slices of the scan. On the 137 it joined 10 right and 1 wrong. fiberjoin was sure of 17 and right every time, and plymatch was sure of 44 and right on 42. windcon wasn't made to jump gaps this size. It can try tears the other two can't measure, and joined 6 right and 4 wrong of those 102.

![Three tears where the tools chose differently, one per scroll](compare.jpg)

These are slices through three tears, seen edge on. We took the first tear in each scroll's list where the tools disagreed and one was right. plymatch happens to be right in all three. Over the three scrolls, 38 tears went to plymatch alone and 10 to fiberjoin alone. The traces are smooth, so the lines leave the papyrus in places.

## Mistakes

![Four tears plymatch got wrong](wrong.jpg)

The top one is the mistake plymatch was surest of, at 99%. fiberjoin picked the same sheet, less surely. The published trace runs into that sheet 2 to 3 mm past the tear, so the published answer might be the wrong one, but we count it as our mistake. The other three are the first in each scroll's list that fiberjoin got right and plymatch got wrong.

plymatch can be sure and wrong. We call a tool sure at 80%. Over all 158 tears plymatch was sure of 47 and right on 45, and fiberjoin was sure of 20 and right on all of them. With the right sheet taken off the list, plymatch was wrongly sure twice and fiberjoin never. `match` only ranks sheets. `join` is the one to act on, and you should still look at a join in the scan before you rely on it.

## Joins

We tested joining at 38 badly cracked places in Scroll 1 (PHerc. Paris 4), which neither tool was built on. "Badly cracked" is the same 40% as above. plymatch made 10 right joins and fiberjoin 0.6.0 made none. Neither made a wrong one in 33 tries. With the best setting for each, chosen afterwards, it's 15 against 8 or 9.

We ran it again with fiberjoin 0.7.0, which came out on 27 December 2026, following the sheet on its 48 um grid instead of 192 um. Both tools get their guess of where the sheet leads from fiberjoin, so both had the finer grid. We decided how we'd read the result before running it.

| fiberjoin 0.7.0, 48 um grid | fiberjoin | plymatch |
|---|---|---|
| Right joins | 2 of 38 | 12 of 38 |
| Wrong joins | 0 of 33 | 0 of 33 |
| Wrong joins, right sheet off the list | 1 of 33 | 0 of 33 |
| Right sheet ranked first | 88 of 116 | 94 of 116 |

That's with both at 80% sure. If you let them join at 60%, plymatch makes 18 right joins and fiberjoin 9. plymatch still makes no wrong ones, and fiberjoin makes 3 over the two kinds of wrong join.

fiberjoin's author chose that grid on other parts of Scroll 1. fiberjoin 0.7.0 also has its own way of joining the pieces of a cut trace, which we haven't tested here. The package and `plymatch-joins` still use 0.6.0, and the rest of this section is about that first run.

![Two places in Scroll 1, one joined and one left open](join.jpg)

In the upper one each side picks the other, so plymatch joins them. In the lower one the left side picks the right sheet, but the right side is 92% sure of the sheet next to it, so it stays open. The correct sheet wasn't on the right side's list. We picked these two to show how it works, and they aren't typical.

- 28 of the 38 stay open in the first run. Only one of the 10 joins is at a sheet torn right through.
- Most joins are where the sheet is least broken: 8 of 23 places with 40 to 60% of the lines cut, 1 of 8 at 60 to 80%, and 1 of 7 above that.
- plymatch ranks the right sheet first more often at all three levels: 48 against 38 of 62, 24 against 14 of 32, and 16 against 11 of 22. These count single rankings, up to three a place: one from each side of the break, and one from the neighbouring sheet.
- None wrong in 33 could still mean a true rate of up to about 9%. The wrong joins on offer all led to a neighbouring sheet.
- fiberjoin's none is mostly caution. Its bar for being sure wasn't set for this test. At 6 or 7 of plymatch's 10 joins, depending on whose surface images it gets, fiberjoin also led to the right sheet from both sides and wasn't sure enough to join. This was version 0.6.0.
- The broken sheet came from one set of the organisers' traces and the candidates from another, so a sheet couldn't be recognised by its own trace. "Right" is where the two sets agree. We left out 29 of the first 74 places because they don't, and those may be the hardest ones. That left 45, and 7 of those couldn't be measured on one side or both.
- We also hid 2 mm of whole papyrus at 25 places. plymatch made 16 right joins and fiberjoin 5, with none wrong of 23 for either. With the best setting for each, chosen afterwards, it's 17 against 10. Which one ranks the right sheet first more often is too close to call there, 60 against 54 of 70.
