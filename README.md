# label-first-pass

A first pass for image labelling. It outlines hundreds of small things in a dish with plain image processing, names
each one by its colour, writes COCO and CVAT files, and counts the corrections a reviewer still has to make.

![A dish of larvae gets magenta and cyan outlines; a close view shows red boxes on missed ones](media/clip.gif)

Made by [`tools/clip.py`](tools/clip.py) from the first pass on the test photo of the pictures below, the one with the
median F1: `python tools/clip.py --data data/coyl --out media/clip.gif` (needs Pillow and ffmpeg). The whole photo
first, then the outlines, magenta for the orange species and cyan for the yellow one; then the crop with the most
larvae, where a red box is a true larva that the first pass missed. The pace is set for reading, not the speed of the
tool.

![A crop of a test photo: larvae outlined in magenta and cyan by species, and red boxes where the first pass missed a larva, mostly where larvae touch](media/first_pass.jpg)

*A crop of the test photo with the median F1 (COYL-1 `huawei_mix_197`, 103 larvae). Magenta: named the orange
species; cyan: named the yellow species. Red boxes are true larvae that the first pass missed, so a reviewer would
draw them. Most of them are larvae that touch each other or lie on the pen line.*

## Results

The data is COYL-1, phone photos of a glass cup of wheat midge larvae with a box around each larva. Settings were
chosen on 51 validation photos. They were then frozen and run once on the 26 test photos and on the 40 test2 photos,
which were taken in 2026 in other rooms and with other phones. The order is in the git history and in
[PROTOCOL.md](PROTOCOL.md). Nothing is trained. A first-pass outline is paired with a true box when their IoU is at
least 0.5. Every table here is printed by `python tools/tables.py` from the files in `results/`.

**Test, 26 photos, 4,268 larvae**

| | F1 | Precision | Recall | Accepted | Adjusted | Deleted | Drawn | Corrections | Median count error |
|---|---|---|---|---|---|---|---|---|---|
| Frozen first pass | 0.756 | 0.864 | 0.673 | 1,753 | 1,119 | 453 | 1,396 | 2,968 of 4,268 (70%) | 17.1% |
| Baseline: Otsu on saturation | 0.192 | 0.176 | 0.212 | 433 | 470 | 4,220 | 3,365 | 8,055 of 4,268 (189%) | 55.3% |
| Ablation: find the cup first | 0.727 | 0.863 | 0.628 | 1,676 | 1,003 | 426 | 1,589 | 3,018 of 4,268 (71%) | 22.2% |
| Ablation: no colour gate | 0.739 | 0.810 | 0.680 | 1,762 | 1,140 | 680 | 1,366 | 3,186 of 4,268 (75%) | 18.2% |

**Test2, 40 photos, 2,145 larvae, other rooms and phones**

| | F1 | Precision | Recall | Accepted | Adjusted | Deleted | Drawn | Corrections | Median count error |
|---|---|---|---|---|---|---|---|---|---|
| Frozen first pass | 0.798 | 0.869 | 0.738 | 1,378 | 204 | 238 | 563 | 1,005 of 2,145 (47%) | 8.2% |
| Baseline: Otsu on saturation | 0.062 | 0.035 | 0.259 | 321 | 235 | 15,289 | 1,589 | 17,113 of 2,145 (798%) | 887.5% |
| Ablation: find the cup first | 0.791 | 0.878 | 0.719 | 1,343 | 200 | 214 | 602 | 1,016 of 2,145 (47%) | 10.5% |
| Ablation: no colour gate | 0.600 | 0.502 | 0.746 | 1,393 | 208 | 1,588 | 544 | 2,340 of 2,145 (109%) | 60.1% |

- **Accepted** means the pair's IoU is at least 0.75, so the reviewer leaves it alone. **Adjusted** means it is
  paired but looser, so the reviewer drags it. **Deleted** is an outline with no larva under it. **Drawn** is a larva
  with no outline. Corrections are adjusted + deleted + drawn.
- **Species by colour.** One hue cut, 25.5 on OpenCV's 0 to 180 scale, chosen on validation, names the species right
  for 93.8% of paired outlines on test (2,695 of 2,872). On test2 that falls to 70.9% (1,121 of 1,582): 64% to 71% on
  the three iPhones, 94.9% on the Samsung. One fixed hue cut does not carry over to other phones and rooms. White
  balance and light are the likely reason; I have not tested that.
- **Speed.** 0.07 seconds per photo on the processor, once the 10 to 24.5 megapixel JPEG is decoded. The pipeline works
  on a copy 1280 pixels on the longer side and scales the outlines back.
- **The colour gate** keeps an outline only if it is saturated and orange to yellow. It is there for the paper
  labels, the pen cross on the base of the cup and the dust seen in the validation photos. It matters most on test2:
  without it, precision falls from 0.869 to 0.502 (1,588 outlines with no larva under them, against 238).
- **Finding the cup first** (a Hough circle, then cutting away the rim) lost on validation (best F1 0.723 against
  0.744) and on both test sets. Here the colour gate already throws out the rim, which is grey glass. On a plain dish
  without a colour cue, cutting away the rim is what keeps it out of the outlines. A test on a drawn dish with a
  bright rim checks that.
- **For scale only:** the COYL-1 authors report precision 0.983 and recall 0.971 on test and test2 together for the
  YOLO detector they trained. That is their number, for a trained model; this pass trains nothing.

![A whole test photo at working size: a glass cup on a dark base with a pen cross and a white paper label; only the larvae are outlined](media/whole_photo.jpg)

*The whole photo. The paper label, the pen cross, the dust and the rim of the cup are not outlined.*

### The pass marks, fixed before the run

| | Mark | Result | |
|---|---|---|---|
| 1 | Test F1 at least 0.10 above the baseline | 0.756 against 0.192 | met |
| 2 | Test corrections at most half the true count | 70% | **missed** |
| 3 | Test median count error at most 15% | 17.1% | **missed** |
| 4 | Test2 F1 within 0.10 of test | 0.798 against 0.756 | met |
| 5 | Test species right for at least 90% of paired outlines | 93.8% | met |

### The two misses

Mostly, larvae that touch. Two or three larvae lying against each other become one blob and one outline, and the
reviewer has to delete or adjust that outline and draw the larvae it covers. I measured this on validation, not on
the test photos: of the 3,566 larvae left to draw there, 3,057 (86%) have their centre inside an outline the first
pass did draw, around them and their neighbours. The other 509 (14%) have no outline at all: too pale to pass the
floor or the colour gate. The densest test photo
(`samsung_orange_3`, 564 larvae) left 203 to draw. Cutting blobs apart at their narrow necks was in the grid, with two
seed spacings, and it did not help on validation. With the wider spacing it hardly ever cut (3 more deletions, F1
0.7440 against 0.7442). With the narrower one it saved 26 drawings but made 196 more deletions, mostly single larvae
cut in pieces (F1 0.738). So the first pass saves most on sparse dishes: on test2, where larvae are fewer and more
spread out, corrections were 47% of the true count and the median count error 8.2%.
Counts on crowded dishes stay a lower bound.

### A vision model on the same photos

The work this comes from used a vision-language model to propose boxes. So, on the validation side only, I asked
gemma3:12b (through Ollama, on the processor) for every larva in seven photos: the five with the fewest larvae and
the two with the most. It was not a candidate for freezing; the protocol fixed that beforehand.

| Photo | Larvae | Boxes given | F1 | Seconds |
|---|---|---|---|---|
| huawei_mix_56 | 4 | 13 | 0.000 | 105.1 |
| huawei_mix_45 | 8 | 0 | 0.000 | 6.6 |
| huawei_mix_44 | 12 | 36 | 0.000 | 221.4 |
| huawei_mix_53 | 12 | 48 | 0.000 | 303.3 |
| huawei_mix_30 | 20 | 26 | 0.000 | 165.6 |
| samsung_orange_2 | 565 | 74 | 0.000 | 476.7 |
| iphone_yellow_1 | 580 | 42 | 0.000 | 357.3 |

Not one of its 239 boxes matched a larva, and only 6 touched one at all. Reading its coordinates as y-first instead
of x-first also gave 0. On the photo with 20 larvae it returned a regular row of 26 boxes, 31 pixels apart, across
an empty part of the photo: a pattern it made up, not things it found. This is one 12-billion-parameter model on
14-pixel larvae, and it says nothing about larger models. It is consistent with how the repo is built: `dish` uses
no model, and `propose` is meant for things a box finds well, such as faces and people. The answers are in
`results/vlm-cache`, keyed by a hash of the pixels, so `python tools/ask_vlm.py --offline` reads them back where the
photos decode and shrink to the same bytes, as they did here.

## Use

```
pip install -e .                       # numpy, OpenCV and Pillow; add [sam] for Segment Anything
firstpass dish photos/*.jpg --out labels/ --label larva --by-hue orange,yellow
firstpass review labels/cvat.xml corrected/cvat.xml
```

`dish` writes `coco.json` and `cvat.xml` for the whole folder, plus a `_outlined.jpg` for each photo, using the frozen
settings in `firstpass/frozen.json`. Those settings were tuned on these larvae: their colour gate keeps only
saturated orange to yellow things. For anything else, add `--any-colour` to turn the gate off, and `--cup hough` to
find a round dish first and cut away its rim, which keeps a bright rim out when there is no colour to tell it apart.
The floor of 60 CIELAB units also suits bright things on a dark base; other photos may need their own tuning. `review` reads the first pass and the file a reviewer saved after
correcting it, in either format, and prints the accepted, adjusted, deleted and drawn counts.

For things that a box finds better than a threshold, `propose` asks a vision model served by Ollama, applies rules,
and can turn boxes into outlines with Segment Anything:

```
firstpass propose photos/*.jpg --ask "face" --ask "person" --model gemma3:12b --rules rules.json --sam sam_vit_b.pth --out labels/
```

The rules are JSON: a minimum score, minimum area or largest share of the picture per label; "this label must sit
inside that one"; and "at least this share of skin-coloured pixels". A rule drops a box only for its own label, and
every dropped box is printed with the rule that dropped it. The model's answers are cached by picture, question and
model, so a rule can be changed and run again without asking the model again.

## How it works

1. **Background.** The photo is shrunk to 1280 pixels and turned to CIELAB. The background is learnt from the
   photo itself. The first guess is the typical colour, so a large clump of larvae is never taken for background.
   Then it is a blur of what is left, which follows uneven light. The blur widens where a clump leaves no background
   near enough.
2. **Things.** A pixel is a thing when it is at least 60 CIELAB units from the background (the frozen floor). Blobs
   smaller than a share of the picture are dropped.
3. **Colour gate.** Each blob's median hue and saturation, inside its outline only, must fall in the range set by
   the settings.
4. **Names.** Each outline is named by its median hue against one cut.
5. **Files.** COCO polygons (category numbers from 1) and CVAT for images 1.1. Both are read back as well, which
   the tests check in both directions.

The whole pipeline is OpenCV and NumPy. A vision model and Segment Anything are optional and used only by `propose`.

## Tests

`pytest` runs 69 tests on drawn pictures, with no data, network or GPU. They cover outlines and holes, the two file
formats both ways, the rules, the cache, the review counts on edge cases such as one true shape and two candidates, a
drawn dish with a rim, glints and uneven light, the colour gate, the command line's exit codes and EXIF rotation.
`python tools/mutants.py` breaks the code on purpose in 44 places, one at a time; the tests catch all 44. Both run in
CI on Python 3.11 and 3.13.

## What was run, December 2026

- `tools/fetch_data.py`: four COYL-1 Parquet files, pinned to one commit of the Hugging Face copy and checked by
  SHA-256. The files used here were downloaded before the script was written and then checked with it; all four
  hashes match, and the pinned address answers.
- `tools/tune.py`: 576 settings on the 51 validation photos (10,384 larvae), about 13 minutes on 10 processor cores.
- `tools/evaluate.py`: first a check that the command-line path on full photos matches the working-size path on
  validation (F1 0.7442 both ways). Then one run on test and test2. It refuses to run a second time.
- `tools/demo.py`: the pictures above. The test photo was picked by a rule, the one with the median F1, not by eye.
- `tools/ask_vlm.py`: gemma3:12b on seven validation photos, on the processor, 27 minutes in all.
- CI on the last code change: 69 tests passed and 44 of 44 deliberate breaks caught, on Python 3.11 and 3.13.

Not run: the train split (nothing is trained) and the unsplit photos. Segment Anything was not run on COYL-1, because
the larvae are outlined from the threshold directly. No figure from the work this comes from is used here.

## Where this comes from

I built an annotation pipeline for a client: a vision-language model to find things, Segment Anything to outline
them, per-project rules, and plain image processing where a model is the wrong tool, as with larvae in a dish. This
repo is a rebuild written from scratch on public data. It has none of that work's code, pictures or figures, and
every number above was measured here.

## Credits

- Data: COYL-1, Dandrifosse et al. (2026), CC BY 4.0, [Zenodo record 24393006](https://zenodo.org/records/24393006),
  through the [Parquet copy on Hugging Face](https://huggingface.co/datasets/dronefreak/COYL-1-Midge-Larvae). The
  pictures above and the clip are made from a COYL-1 test photo with my outlines and the dataset's boxes drawn on it
  (changes: scaled, cropped, recompressed as JPEG or GIF, outlines, boxes and captions added). They stay under CC BY 4.0
  with the same credit.
- Segment Anything: Kirillov et al., Meta AI, Apache-2.0 (optional).

MIT licence.
