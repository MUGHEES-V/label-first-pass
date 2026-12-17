# Protocol

Written on 17 December 2026, before the tuning run and before any test photo was opened. The git history shows the
order: this file and the code first, then the tuning result, then the held-out run.

## What had been seen before this was written

- Eight tuning photos (COYL-1 validation) as small pictures on one sheet. Every photo has things that are not
  larvae: paper labels with numbers, a black pen cross on the base of the cup, white dust and grain husks. In most
  Huawei photos the cup is larger than the frame, so its rim is cut off.
- A first look at the pipeline on all 51 tuning photos, with a few hand-picked settings. Three things came out of
  it: the outlines were about 20% larger than the tight true boxes, which a higher difference floor fixes (F1 0.34
  at a floor of 6, 0.66 at 45, still rising); cutting touching blobs apart split single larvae into pieces when the
  seeds were only 2 pixels apart, so the seed spacing became its own setting (`neck`); and the saturation baseline
  sat at F1 0.24. The colour gate, for the paper and the pen, was written after the sheet of eight photos and was
  part of that first look.
- No test or test2 photo has been opened, run or counted.

## Data

COYL-1 (Dandrifosse et al., 2026, CC BY 4.0, Zenodo record 24393006): phone photos of a glass cup with wheat midge
larvae of two species, Sitodiplosis mosellana (orange) and Contarinia tritici (yellow), a box around every larva,
labelled in CVAT. I use the Parquet copy on Hugging Face (`dronefreak/COYL-1-Midge-Larvae`, `full` config, original
JPEGs), pinned to one commit, with SHA-256 checks in `tools/fetch_data.py`.

| Side | Split | Photos | Larvae |
|---|---|---|---|
| Tuning | validation | 51 | 10,384 |
| Test | test | 26 | counted in the held-out run |
| Different source | test2 (2026, other rooms and phones) | 40 | counted in the held-out run |

The train split (177 photos) and the unsplit photos are not used: nothing here is trained.

## What is measured

A first pass is judged by the work it leaves a reviewer. Each outline's box is paired with at most one true box,
best overlaps first, when their IoU is at least 0.5. A pair with IoU of at least 0.75 is **accepted** as it is; a
pair below that is **adjusted**; an outline with no partner is **deleted**; a true box with no partner is **added**,
that is, drawn by hand. Corrections are adjusted + deleted + added. I report all four counts, F1 over all larvae,
precision, recall, the median count error per photo (|outlines − true count| / true count), and the share of paired
outlines whose species is named right by hue.

All of it is measured at a working size of 1280 pixels on the longer side (the photos are 12 to 16 megapixels, but
see the note at the end; a larva is then about 14 pixels long). The command line works the same way: it shrinks the
photo, outlines, and scales the outlines back.

## Choosing the settings

`tools/tune.py` runs every combination below on the 51 tuning photos, 576 in all:

| Setting | Values |
|---|---|
| threshold (times the background's noise) | 4, 8 |
| floor (CIELAB units) | 30, 45, 60, 80 |
| open (share of the dish radius) | 0, 0.001 |
| min_area (share of the dish area) | 0.00001, 0.00003 |
| colour gate | off; hue 5 to 40 with saturation ≥ 60; hue 5 to 40 with saturation ≥ 100 |
| split | off; on with neck 0.02; on with neck 0.03 |
| cup | Hough circle first; none, the whole photo |

Fixed: shrink 0.10, blur 0.12, outline tolerance 1 pixel of the photo, working size 1280. The highest F1 is frozen
into `firstpass/frozen.json`; a tie goes to fewer corrections, then to the first in the grid's order. The hue cut
between the species is then chosen on the paired outlines of that setting, from 10 to 40 in steps of 0.5, as the
cut that names the most right.

The baseline is Otsu's threshold on saturation over the whole photo, one outline per blob of 4 pixels or more. It has
nothing to tune.

## Checks before the test photos are opened

`tools/evaluate.py` first runs the frozen pass the way the command line does, on the full tuning photos, and compares
it with the working-size numbers from tuning. A difference above 0.01 F1 would mean the tuning numbers do not
describe the command line; it is reported either way.

## Pass marks for the one held-out run

1. On test, the frozen first pass beats the saturation baseline by at least 0.10 F1.
2. On test, corrections are at most half the true count: the reviewer does less than half the work of labelling
   from nothing, counting a deletion as a whole correction.
3. On test, the median count error per photo is at most 15%.
4. On test2, F1 is within 0.10 of test.
5. On test, at least 90% of paired outlines get the right species by hue.

Two ablations are reported next to the frozen pass and judged by nothing: the other cup choice, and no colour gate.
The authors of COYL-1 report a YOLO detector trained on 177 photos at precision 0.983 and recall 0.971 on test and
test2 together. I quote it as theirs, for scale; it is a trained model and this is not.

## A vision model on the same photos

The case this repo comes from used a vision model to propose boxes. On the tuning side only, `tools/ask_vlm.py` asks
gemma3:12b (through Ollama, on the processor) for every larva in seven tuning photos: the five with the fewest
larvae and the two with the most. Its answers are cached and committed, and scored the same way. It is a check of
whether that path suits hundreds of small things, not a candidate for freezing.

## After the held-out run

Every number goes into the README, passes and misses alike. The settings are not changed and the test photos are
not run again.

## Changed after tuning, 17 December 2026

- The tie rule above now ends with "then to the first in the grid's order". Four settings tied on F1 and
  corrections. They differ only in the threshold and in `open`, which at a floor of 60 and with no cup change no
  pixel, so they give the same outlines. The grid order picks the one the tuning run had picked.
- "The photos are 12 to 16 megapixels" was wrong: they are 10 to 24.5 (the 24.5 are in test2), as the width and height
  recorded in the files show. Nothing depended on it; everything works at 1280 pixels on the longer side.
